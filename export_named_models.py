"""Create convenient named copies of baseline and finetuned weights.

It will copy:
- baseline best.pt -> models/baseline.pt
- finetuned gentle e10 best.pt -> models/best_epoch10.pt

Run:
  python .\export_named_models.py

You can then point app.py (or UI) to these stable filenames.
"""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

BASELINE_SRC = ROOT / r"runs\classify\runs_cls\yolo11_vulgar_nonvulgar-2\weights\best.pt"
FINETUNE_E10_SRC = ROOT / r"runs\classify\runs_cls\yolo11_finetune_thumbnails_gentle_e10\weights\best.pt"

BASELINE_DST = MODELS_DIR / "baseline.pt"
FINETUNE_E10_DST = MODELS_DIR / "best_epoch10.pt"


def copy_weight(src: Path, dst: Path):
    if not src.is_file():
        raise FileNotFoundError(f"Missing weight: {src.resolve()}")
    shutil.copy2(src, dst)
    print(f"Copied: {src} -> {dst}")


def main():
    copy_weight(BASELINE_SRC, BASELINE_DST)
    copy_weight(FINETUNE_E10_SRC, FINETUNE_E10_DST)

    print("\nDone. Named weights are in:")
    print(MODELS_DIR.resolve())


if __name__ == "__main__":
    main()
