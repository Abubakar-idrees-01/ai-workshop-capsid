"""Train YOLO11n on the IUB student-card dataset.

    python train.py

Everything is set below -- edit the numbers and run it again.
"""
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent
DATA = HERE / "data" / "data.yaml"


# The main-guard is required on Windows. Ultralytics loads data in worker
# processes, and without it Windows re-imports this file in every worker and
# crashes with "An attempt has been made to start a new process before the
# current process has finished its bootstrapping phase."
if __name__ == "__main__":

    # the nano weights are in this folder, so nothing is downloaded.
    # plain YOLO("yolo11n.pt") also works -- it fetches them from the internet.
    model = YOLO(HERE / "yolo11n.pt")   # nano, pretrained on COCO

    model.train(
        data=str(DATA),
        epochs=100,
        imgsz=960,      # keep >= 800: 'semester'/'session' are ~30 px tall and
                        # vanish at the usual 640
        batch=8,
        fliplr=0.0,     # never mirror -- the model would learn backwards text
        name="iub_card_yolo11n",
    )

    # how good is it? run the held-out test split
    metrics = model.val(data=str(DATA), split="test")
    print("test mAP50   :", round(float(metrics.box.map50), 4))
    print("test mAP50-95:", round(float(metrics.box.map), 4))

    print("\nweights saved to:", model.trainer.best)
