"""Rename + convert finetune PNG/JPG to consistent JPG names for Ultralytics classification.

Expected input structure (already exists):
  dataset_finetune/
    train/vulgar/*.png
    train/nonvulgar/*.png
    val/vulgar/*.png
    val/nonvulgar/*.png

What it does:
- Converts supported images to JPG (RGB)
- Renames sequentially per split+class:
    train/vulgar/vulgar_00001.jpg ...
    val/nonvulgar/nonvulgar_00001.jpg ...
- Creates a backup folder next to each class folder, containing originals.

Run (PowerShell, venv active, in project root):
  python .\rename_convert_finetune.py

Dependency:
  pip install pillow
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image
import shutil


DATASET_DIR = Path("dataset_finetune")
SPLITS = ["train", "val"]
CLASSES = ["vulgar", "nonvulgar"]

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# If True, keeps a backup of original files in a sibling folder "_backup".
MAKE_BACKUP = True


def iter_images(folder: Path):
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            yield p


def convert_to_jpg(src: Path, dst: Path) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=95, optimize=True)


def main() -> None:
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR.resolve()}")

    for split in SPLITS:
        for cls in CLASSES:
            cls_dir = DATASET_DIR / split / cls
            if not cls_dir.exists():
                print(f"Skip missing: {cls_dir}")
                continue

            images = list(iter_images(cls_dir))
            if not images:
                print(f"No images found in: {cls_dir}")
                continue

            backup_dir = cls_dir / "_backup"
            if MAKE_BACKUP:
                backup_dir.mkdir(exist_ok=True)

            tmp_out = cls_dir / "_tmp_converted"
            if tmp_out.exists():
                shutil.rmtree(tmp_out)
            tmp_out.mkdir()

            # Convert everything to tmp folder with final naming
            counter = 1
            for src in images:
                dst = tmp_out / f"{cls}_{counter:05d}.jpg"
                try:
                    convert_to_jpg(src, dst)
                except Exception as e:
                    print(f"[WARN] Failed converting {src.name}: {e}")
                counter += 1

            # Backup originals then replace folder contents
            if MAKE_BACKUP:
                for src in images:
                    shutil.move(str(src), str(backup_dir / src.name))
            else:
                for src in images:
                    src.unlink(missing_ok=True)

            # Move converted jpgs into class folder
            for jpg in sorted(tmp_out.glob("*.jpg")):
                shutil.move(str(jpg), str(cls_dir / jpg.name))

            shutil.rmtree(tmp_out)

            print(f"Done {split}/{cls}: wrote {counter - 1} JPG(s). Backup: {'yes' if MAKE_BACKUP else 'no'}")

    print("\nFinished. dataset_finetune is ready for training.")


if __name__ == "__main__":
    main()
