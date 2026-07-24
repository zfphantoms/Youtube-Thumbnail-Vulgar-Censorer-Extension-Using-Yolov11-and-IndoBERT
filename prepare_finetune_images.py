"""Prepare finetune images for Ultralytics classification.

What it does:
- Walk input folders: dataset_finetune_raw/{vulgar,nonvulgar}
- Converts images to JPG (RGB) and optionally resizes (keeps aspect, pads to square)
- Renames consistently: vulgar_00001.jpg / nonvulgar_00001.jpg
- Writes to output folders: dataset_finetune/train/{vulgar,nonvulgar}

Usage (PowerShell):
  python .\prepare_finetune_images.py

Notes:
- Put your manually-copied screenshots into:
    dataset_finetune_raw\vulgar\
    dataset_finetune_raw\nonvulgar\
- Supported input formats: png, jpg, jpeg, webp, bmp
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image


RAW_DIR = Path("dataset_finetune_raw")
OUT_DIR = Path("dataset_finetune")
CLASSES = ["vulgar", "nonvulgar"]

# If set to an integer (e.g., 640), images will be resized and padded to a square.
# If None, images are only converted to JPG without resizing.
IMG_SIZE: int | None = None


def _iter_images(folder: Path):
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def _make_square(im: Image.Image, size: int) -> Image.Image:
    """Resize keeping aspect ratio, pad to square (size x size)."""
    im = im.convert("RGB")
    w, h = im.size
    scale = size / max(w, h)
    nw, nh = int(w * scale), int(h * scale)
    im_r = im.resize((nw, nh), Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(im_r, (left, top))
    return canvas


def main():
    # Ensure output structure
    for split in ["train"]:
        for cls in CLASSES:
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        src_dir = RAW_DIR / cls
        if not src_dir.exists():
            print(f"Skip: missing {src_dir}")
            continue

        dst_dir = OUT_DIR / "train" / cls

        # Reset counter each class
        counter = 1

        for src in _iter_images(src_dir):
            dst_name = f"{cls}_{counter:05d}.jpg"
            dst_path = dst_dir / dst_name

            try:
                with Image.open(src) as im:
                    if IMG_SIZE is None:
                        out = im.convert("RGB")
                    else:
                        out = _make_square(im, IMG_SIZE)
                    out.save(dst_path, format="JPEG", quality=95, optimize=True)
            except Exception as e:
                print(f"[WARN] Failed converting {src}: {e}")
                counter += 1
                continue

            counter += 1

        print(f"Done class '{cls}': wrote {counter - 1} JPGs to {dst_dir}")

    print("\nFinished. You can now finetune using data=dataset_finetune")


if __name__ == "__main__":
    # Pillow is required: pip install pillow
    main()
