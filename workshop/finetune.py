"""Fine-tune best.pt on the card dataset, keep it only if it scores better.

    python finetune.py

1. Scores the current best.pt on the held-out test split.
2. Trains further from best.pt (small learning rate, CPU).
3. Scores the new weights on the same test split.
4. If the new weights are better, best.pt is replaced (old one kept as
   best_before_finetune.pt). Otherwise best.pt is left untouched.
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent
DATA = str(HERE / "data" / "data.yaml")
WEIGHTS = HERE / "best.pt"


def score(weights):
    m = YOLO(str(weights)).val(data=DATA, split="test", imgsz=960, device="cpu",
                               batch=4, plots=False, verbose=False)
    return float(m.box.map50), float(m.box.map)  # mAP50, mAP50-95


if __name__ == "__main__":  # main-guard needed for data-loader workers
    before = score(WEIGHTS)
    print(f"\nBEFORE  test mAP50={before[0]:.4f}  mAP50-95={before[1]:.4f}\n", flush=True)

    model = YOLO(str(WEIGHTS))
    model.train(
        data=DATA,
        epochs=30,
        patience=8,       # stop early if validation stops improving
        imgsz=960,        # 'semester'/'session' text is small; keep resolution high
        batch=8,
        device="cpu",
        workers=2,
        optimizer="AdamW",
        lr0=0.0005,       # small: we are refining a trained model, not starting over
        warmup_epochs=1,
        fliplr=0.0,       # never mirror cards (text would read backwards)
        project=str(HERE / "runs"),
        name="finetune",
        exist_ok=True,
        plots=False,
    )
    new = Path(model.trainer.best)

    after = score(new)
    print(f"\nAFTER   test mAP50={after[0]:.4f}  mAP50-95={after[1]:.4f}", flush=True)

    if after[1] > before[1]:
        shutil.copy2(WEIGHTS, HERE / "best_before_finetune.pt")
        shutil.copy2(new, WEIGHTS)
        print("RESULT  improved -> best.pt replaced (old copy: best_before_finetune.pt)")
    else:
        print("RESULT  no improvement -> best.pt kept as it was")
