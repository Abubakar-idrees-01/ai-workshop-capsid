"""Run the trained model on an image and show the detections.

    python detect.py                           # a sample image from the test set
    python detect.py path/to/image.jpg         # one image
    python detect.py path/to/folder            # every image in the folder
    python detect.py path/to/folder --no-show  # just save, don't open windows

The annotated image is always written to predictions/. It is also opened in a
window unless you pass --no-show (press any key to move on, 'q' to stop).
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).parent
WEIGHTS = HERE / "best.pt"
OUT = HERE / "predictions"

flags = {a for a in sys.argv[1:] if a.startswith("-")}
paths = [a for a in sys.argv[1:] if not a.startswith("-")]
show = "--no-show" not in flags

source = Path(paths[0]) if paths \
    else HERE / "data" / "images" / "test" / "iub_card_0007.jpg"

if not source.exists():
    sys.exit(f"not found: {source}")

model = YOLO(WEIGHTS)
results = model.predict(str(source), conf=0.25, imgsz=960, verbose=False)

OUT.mkdir(exist_ok=True)
for r in results:
    name = Path(r.path).name
    print(f"\n{name}  --  {len(r.boxes)} detections")
    print(f"  {'class':<12}{'conf':>6}   box (x1, y1, x2, y2)")
    print("  " + "-" * 50)
    for b in sorted(r.boxes, key=lambda b: int(b.cls.item())):
        label = r.names[int(b.cls.item())]
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        print(f"  {label:<12}{float(b.conf.item()):>6.2f}   "
              f"({x1}, {y1}, {x2}, {y2})")

    annotated = r.plot()                      # numpy image with boxes drawn
    saved = OUT / name
    cv2.imwrite(str(saved), annotated)
    print(f"  saved -> {saved}")

    if show:
        try:
            cv2.imshow(name, annotated)
            print("  press any key for the next image, 'q' to stop showing")
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == ord("q"):
                show = False
        except cv2.error:
            print("  (no display available -- open the saved image instead)")
            show = False

print(f"\ndone. annotated images are in {OUT}")
