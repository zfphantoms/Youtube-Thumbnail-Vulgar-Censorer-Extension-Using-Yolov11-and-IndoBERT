"""Download and cache IndoBERT pretrained model + tokenizer for offline/controlled training.

Why this script:
- Training/download can fail with 401 (auth) or with torch>=2.6 restriction for .bin weights.
- We prefer safetensors when available.

Usage (PowerShell, venv active):
  huggingface-cli login
  python .\download_indobert_pretrained.py

Or token via env var:
  $env:HF_TOKEN="hf_xxx"; python .\download_indobert_pretrained.py

This will create:
  models/IndoBERT Pretrained (HF Cache)/

Then train using local path:
  python .\train_indobert_text.py --model_dir "models/IndoBERT Pretrained (HF Cache)"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_REPO_ID = "indobenchmark/indobert-large-p2"
DEFAULT_OUTDIR = Path("models") / "IndoBERT Pretrained (HF Cache)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUTDIR))
    ap.add_argument(
        "--task_head",
        action="store_true",
        help="Also download a sequence-classification head (num_labels=2).",
    )
    args = ap.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repo: {args.repo_id}")
    print(f"Output: {out_dir.resolve()}")
    if token:
        print("Auth: using token from env (HF_TOKEN/HUGGINGFACE_HUB_TOKEN)")

    # 1) Tokenizer + config do not require torch.load
    print("Downloading tokenizer...")
    tok = AutoTokenizer.from_pretrained(args.repo_id, use_fast=True, token=token)
    tok.save_pretrained(out_dir)

    print("Downloading config...")
    cfg = AutoConfig.from_pretrained(args.repo_id, token=token)
    cfg.save_pretrained(out_dir)

    # 2) Model weights: prefer safetensors to avoid torch.load restrictions
    try:
        if args.task_head:
            print("Downloading model (sequence classification head, num_labels=2)...")
            model = AutoModelForSequenceClassification.from_pretrained(
                args.repo_id,
                num_labels=2,
                token=token,
                use_safetensors=True,
            )
        else:
            print("Downloading model (base encoder)...")
            model = AutoModel.from_pretrained(
                args.repo_id,
                token=token,
                use_safetensors=True,
            )

        # Save in safetensors format if possible
        model.save_pretrained(out_dir, safe_serialization=True)
        print("Model saved (safe_serialization=True).")

    except Exception as e:
        # If torch version blocks loading .bin weights, we still likely downloaded safetensors
        # (as files) into cache, but couldn't load them into torch.
        print("\nWARNING: Model could not be instantiated in this environment.")
        print("Reason:", repr(e))
        print("\nWhat you can do next:")
        print("1) Recommended: upgrade torch to >= 2.6 (security requirement) OR")
        print("2) Ensure safetensors is used everywhere (we already request use_safetensors=True).")
        print("\nEven if this warning appears, tokenizer/config are already downloaded.")
        print("You can try training directly; Transformers may load safetensors without hitting torch.load.")

    print("\nDone.")
    print("Train using local path:")
    print(f"  python .\\train_indobert_text.py --model_dir \"{out_dir}\"\n")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
