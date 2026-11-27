"""IUB student card reader: YOLO11n finds the fields, PaddleOCR reads them.

    python app.py        # then open http://127.0.0.1:8005

Everything runs locally on this computer. Upload one or more card photos;
each one is read (YOLO finds the fields, PaddleOCR reads the text, ZXing
decodes the QR) and appended as a row to student_cards.xlsx. The page shows
all rows in a table and offers the workbook as a download.
"""
import base64
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Models are already on disk: don't contact Paddle's model servers on start-up.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from openpyxl import Workbook, load_workbook

HERE = Path(__file__).parent
WEIGHTS = HERE / "best.pt"
WORKBOOK = HERE / "student_cards.xlsx"

TEXT_FIELDS = ["name", "student_id", "department", "semester", "session", "expiry"]
COLUMNS = ["processed_at", "image", *TEXT_FIELDS, "qr_code"]
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FIELD_LEN = 200

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB per image (one image per request)

# --- models: loaded once, on first use -------------------------------------

_models = {}
_model_lock = threading.Lock()


def models():
    with _model_lock:
        if not _models:
            from paddleocr import PaddleOCR
            from ultralytics import YOLO

            _models["yolo"] = YOLO(str(WEIGHTS))
            # Light (mobile) PP-OCRv5 detector + recognizer. The detector finds
            # each text line and straightens it, which handles tilted card photos.
            _models["ocr"] = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, device="cpu",
                enable_mkldnn=False,  # oneDNN backend crashes on these models in paddle 3.3
            )
    return _models["yolo"], _models["ocr"]


# --- image helpers -----------------------------------------------------------


def best_boxes(result):
    """Highest-confidence box for each class name."""
    best = {}
    for b in result.boxes:
        label = result.names[int(b.cls.item())]
        conf = float(b.conf.item())
        if label not in best or conf > best[label][0]:
            best[label] = (conf, [int(v) for v in b.xyxy[0].tolist()])
    return best


def crop(img, box, pad=0.08, min_height=48):
    """Crop with a little padding; upscale small crops so OCR can read them."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad * 2)
    c = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
    if c.size and c.shape[0] < min_height:
        s = min_height / c.shape[0]
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return c


def decode_qr(*images):
    import zxingcpp

    for im in images:
        if im is None or not im.size:
            continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for code in zxingcpp.read_barcodes(gray):
            if code.text:
                return code.text
    return ""


# --- text clean-up -----------------------------------------------------------

LABEL_WORDS = re.compile(
    r"^\s*(student\s*id|id\s*no\.?|reg(istration)?\s*no\.?|name|department|dept\.?|"
    r"semester|session|expiry|expires|valid\s*till|valid\s*upto|valid\s*until)\s*[:.\-]?\s*",
    re.IGNORECASE,
)


def clean(field, text):
    text = re.sub(r"\s+", " ", text).strip(" :;|.,")
    text = LABEL_WORDS.sub("", text).strip(" :;|.,")
    if field == "student_id":
        text = text.replace(" ", "").upper()
    elif field == "session":  # "2019 - 23" -> "2019-23"
        text = re.sub(r"\s*[-–—]\s*", "-", text)
    elif field == "expiry":  # drop a garbled "VALID TILL" label: keep the date at the end
        m = re.search(r"(\d{1,2}[\s\-/.]+)?([A-Za-z]{3,9}|\d{1,2})[\s\-/.]+\d{2,4}$", text)
        if m:
            text = m.group(0)
    elif field == "semester":  # "4 th" -> "4th"
        text = re.sub(r"(\d)\s+(st|nd|rd|th)\b", r"\1\2", text, flags=re.IGNORECASE)
    return text


# --- the pipeline: detect -> crop -> read ------------------------------------


def expand(box, frac, w, h):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return [max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(w, int(x2 + dx)), min(h, int(y2 + dy))]


def assign_lines(lines, box):
    """Text of the OCR line that sits most inside a YOLO field box."""
    bx1, by1, bx2, by2 = box
    best, best_area = "", 0.0
    for text, (x1, y1, x2, y2) in lines:
        iw = min(x2, bx2) - max(x1, bx1)
        ih = min(y2, by2) - max(y1, by1)
        if iw <= 0 or ih <= 0:
            continue
        inter = iw * ih
        if inter / max(1, (x2 - x1) * (y2 - y1)) < 0.4:  # line mostly outside the box
            continue
        if inter > best_area:
            best, best_area = text, inter
    return best


def read_card(img):
    """Return (fields, yolo_result); fields is None when no card is found."""
    yolo, ocr = models()
    result = yolo.predict(img, imgsz=960, conf=0.25, device="cpu", verbose=False)[0]
    boxes = best_boxes(result)
    if "card" not in boxes and not any(f in boxes for f in TEXT_FIELDS):
        return None, result

    # OCR only the card region (faster than the whole photo), then map each
    # detected text line back to the YOLO field box it falls in.
    h, w = img.shape[:2]
    cx1, cy1, cx2, cy2 = expand(boxes["card"][1], 0.03, w, h) if "card" in boxes else [0, 0, w, h]
    res = ocr.predict(img[cy1:cy2, cx1:cx2])[0]
    lines = []
    for text, poly in zip(res["rec_texts"], res["rec_polys"]):
        xs, ys = poly[:, 0] + cx1, poly[:, 1] + cy1
        lines.append((text, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))))

    fields = {f: "" for f in TEXT_FIELDS}
    for f in TEXT_FIELDS:
        if f in boxes:
            fields[f] = clean(f, assign_lines(lines, expand(boxes[f][1], 0.1, w, h)))

    qr_crop = crop(img, boxes["qr_code"][1], pad=0.15) if "qr_code" in boxes else None
    fields["qr_code"] = decode_qr(qr_crop, img)
    # The QR encodes ".../verify?sid=<student id>"; a decoded QR is exact,
    # so it beats OCR for the ID whenever it is available.
    sid = parse_qs(urlparse(fields["qr_code"]).query).get("sid", [""])[0].strip()
    if sid:
        fields["student_id"] = sid
    return fields, result


# --- Excel -------------------------------------------------------------------

_xlsx_lock = threading.Lock()


def append_row(values):
    """Append one row; every value stored as text so nothing runs as a formula."""
    with _xlsx_lock:
        if WORKBOOK.exists():
            wb = load_workbook(WORKBOOK)
            ws = wb.active
        else:
            wb = Workbook()
            ws = wb.active
            ws.title = "Students"
            ws.append(COLUMNS)
        row = ws.max_row + 1
        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=col, value=str(value))
            cell.data_type = "s"
            cell.number_format = "@"
        # write to a temp file then swap it in, so a crash never leaves a half-written workbook
        fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=HERE)
        os.close(fd)
        try:
            wb.save(tmp)
            os.replace(tmp, WORKBOOK)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


# --- routes ------------------------------------------------------------------


def read_rows():
    if not WORKBOOK.exists():
        return []
    with _xlsx_lock:
        wb = load_workbook(WORKBOOK, read_only=True)
        rows = [dict(zip(COLUMNS, ["" if v is None else str(v) for v in r]))
                for r in wb.active.iter_rows(min_row=2, values_only=True)]
        wb.close()
    return rows


def thumbnail(img, width=480):
    s = width / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(jpg.tobytes()).decode() if ok else ""


@app.get("/")
def index():
    resp = app.make_response(render_template("index.html"))
    resp.headers["Cache-Control"] = "no-store"  # always serve the current page, never a stale copy
    return resp


@app.get("/api/rows")
def rows():
    return jsonify(rows=read_rows())


@app.post("/api/process")
def process():
    """Read one card image and append it to the workbook."""
    upload = request.files.get("image")
    if not upload or not upload.filename:
        return jsonify(error="No image received."), 400
    filename = Path(upload.filename).name[:MAX_FIELD_LEN]
    if Path(filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify(error="Only JPG, PNG or WebP images are accepted."), 400
    img = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="Not a readable image."), 400

    start = time.perf_counter()
    fields, result = read_card(img)
    if fields is None:
        return jsonify(error="No student card found in this image."), 422

    row = {"processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "image": filename,
           **{k: v[:MAX_FIELD_LEN] for k, v in fields.items()}}
    append_row([row[c] for c in COLUMNS])
    return jsonify(row=row, preview=thumbnail(result.plot()),
                   elapsed_seconds=round(time.perf_counter() - start, 2))


@app.get("/api/workbook")
def workbook():
    if not WORKBOOK.exists():
        return jsonify(error="No cards saved yet."), 404
    with _xlsx_lock:
        data = WORKBOOK.read_bytes()
    return send_file(BytesIO(data), as_attachment=True, download_name="student_cards.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 16 MB."), 413


if __name__ == "__main__":
    # localhost only: the workbook holds student data
    app.run(host="127.0.0.1", port=8005, debug=False, threaded=True)
