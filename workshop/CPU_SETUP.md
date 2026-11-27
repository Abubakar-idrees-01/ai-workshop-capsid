# CPU-only card reader setup

This guide is for Linux with Python 3.12. It creates a new virtual environment;
it does not require an NVIDIA GPU, CUDA, or a GPU version of PaddlePaddle.
Run the commands from the app directory. Python's `venv` module and internet
access are required.

## App files

To run the existing app, place these files together:

```text
app.py
best.pt
templates/
  index.html
```

`best.pt` is the trained student-card detector. It must be supplied separately
if it is not included with the project. The training dataset and `yolo11n.pt`
are not needed for inference. Do not copy a real `student_cards.xlsx` unless
the recipient is authorized to receive its student data.

## Create the environment

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --upgrade pip
```

Install CPU-only PyTorch and torchvision first. The CPU wheel index is
important: installing PyTorch from a general index may select GPU packages.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the CPU PaddlePaddle package and the remaining libraries:

```bash
python -m pip install paddlepaddle==3.3.1 paddleocr==3.5.0 paddlex==3.5.2 ultralytics==8.4.165 Flask==3.1.3 openpyxl==3.1.5 zxing-cpp==2.3.0 opencv-python==5.0.0.93 numpy==2.5.3
python -m pip check
```

These versions match the existing app's environment, except that this guide
installs CPU builds of PyTorch and PaddlePaddle. Do not install
`paddlepaddle-gpu` in this environment.

Check that both frameworks are CPU builds and that the app imports:

```bash
python -c "import torch, paddle, app; print('PyTorch CUDA build:', torch.version.cuda); print('Paddle CUDA build:', paddle.is_compiled_with_cuda()); assert torch.version.cuda is None and not paddle.is_compiled_with_cuda()"
```

The expected output is `PyTorch CUDA build: None` and `Paddle CUDA build:
False`. Warnings about missing `ccache` do not prevent normal inference.

## Run

```bash
python app.py
```

Open http://127.0.0.1:8005 and select **CPU**. The first upload loads the
models and may download PaddleOCR model files, so it needs internet access and
can take longer. Subsequent requests reuse the loaded models. The existing UI
also offers GPU mode, but that option will report an error in this CPU-only
environment. ZXing runs on CPU in either mode.

Each successful upload appends a row to `student_cards.xlsx` in the app
directory. The download button serves that file. Keep the spreadsheet private:
it contains student details. The server is configured for localhost and is not
a production deployment.

## Context for rebuilding the app

Build a local Flask app on `127.0.0.1:8005` that accepts one image at a time.
Use the supplied `best.pt` with Ultralytics YOLO on CPU (`imgsz=960`,
`conf=0.25`). Its classes are `card`, `photo`, `qr_code`, `name`, `student_id`,
`department`, `semester`, `session`, `expiry`, and `logo`. For each text field,
crop the highest-confidence detected box and send the crop to PaddleOCR 3.x on
CPU. Clean field-label fragments from results. Decode the QR crop using
`zxingcpp`, falling back to the full image if needed.

Display the annotated image, extracted fields, QR payload, and total server
processing time. Append one row per successful image to an Excel workbook with
columns `processed_at`, `image`, `name`, `student_id`, `department`,
`semester`, `session`, `expiry`, and `qr_code`; preserve existing rows and
store values as text to avoid Excel formula execution. Offer a workbook
download, validate uploads, and leave fields blank when they cannot be read.
OCR and QR decoding can make mistakes, so the results should be reviewed.