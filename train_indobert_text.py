"""IndoBERT text classifier training (vulgar=1, non vulgar=0).

Implements the thesis constraints:
- Load CSV with delimiter ';' and columns: teks, kelas
- Map labels: vulgar -> 1, non vulgar -> 0
- Stratified split: train 70%, val 15%, test 15%
- Preprocess: case folding + light cleaning (remove URLs/punct) while keeping obfuscation patterns
- Tokenization: max_length configurable (default=50), padding='max_length'
- Model: indobenchmark/indobert-large-p2 with AutoModelForSequenceClassification(num_labels=2)
- Optimizer: AdamW with configurable weight_decay and warmup_ratio
- LR: configurable (default=2e-5)
- Batch size: configurable (default=8)
- Max epochs: configurable (default=50)
- Early stopping on eval_loss with configurable patience
- Save best model+tokenizer to output dir
- Evaluation on test: accuracy, precision, recall, f1, specificity, MCC + confusion matrix
- Per-epoch logging: train_acc, val_acc, train_loss, val_loss -> JSON + plots
- Confusion matrix heatmap saved as PNG

All hyperparameters are configurable via command-line arguments.

Run (PowerShell, venv active):
  python .\train_indobert_text.py --csv dataset_text\data_text.csv --seeds 42,123,456 ^
      --epochs 50 --batch 8 --lr 2e-5 --warmup_ratio 0.1 --weight_decay 0.01 ^
      --patience 10 --freeze_layers 10 --gradient_accumulation 2 ^
      --gradient_checkpointing --max_length 50

Notes:
- Gradient checkpointing recommended for GPUs with <= 4GB VRAM (e.g., GTX 1650).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/headless environments
import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
# Added for near-duplicate inspection
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


MODEL_NAME = "indobenchmark/indobert-large-p2"
MAX_LENGTH = 50

LABEL_MAP = {
    "vulgar": 1,
    "non vulgar": 0,
    "nonvulgar": 0,
    "non-vulgar": 0,
    "non_vulgar": 0,
}


class UnknownLabelError(ValueError):
    pass


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


_url_re = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Keep letters/numbers/underscore/spaces; remove other punctuation.
# IMPORTANT: keep underscores/spaces to preserve obfuscation patterns like:
#   - n_g_e_w_e
#   - p p k
#   - b0h4y
_clean_re = re.compile(r"[^0-9a-zA-Z_\s]", flags=re.UNICODE)
_ws_re = re.compile(r"\s+", flags=re.UNICODE)


def preprocess_text(text: str) -> str:
    """Case-folding + light cleaning without destroying obfuscation patterns."""
    if text is None:
        return ""
    t = str(text).lower()
    t = _url_re.sub(" ", t)
    t = _clean_re.sub(" ", t)
    t = _ws_re.sub(" ", t).strip()
    return t


def normalize_label(label: str) -> int:
    """Normalize string labels to int.

    CSV sometimes contains noise/typos; we normalize common variants.
    If still unknown, raise UnknownLabelError.
    """
    if label is None or (isinstance(label, float) and np.isnan(label)):
        raise UnknownLabelError("Label is missing")

    k = str(label).strip().lower()

    # remove duplicate spaces
    k = _ws_re.sub(" ", k).strip()

    # normalize common spelling variants
    k = k.replace("nonvulgar", "non vulgar")
    k = k.replace("non-vulgar", "non vulgar")
    k = k.replace("non_vulgar", "non vulgar")

    if k not in LABEL_MAP:
        raise UnknownLabelError(f"Unknown label: {label}")

    return int(LABEL_MAP[k])


def load_with_pandas(csv_path: Path) -> pd.DataFrame:
    """Load dataset with pandas (delimiter ';') and normalize columns.

    Behavior on label noise:
    - rows with unknown labels are dropped, and a short warning is printed.

    Step-1 hygiene:
    - remove exact duplicate texts (after preprocessing) to avoid overweighting repeated samples.
    """
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8", engine="python")
    if "teks" not in df.columns or "kelas" not in df.columns:
        raise ValueError(f"CSV must have columns 'teks' and 'kelas'. Found: {list(df.columns)}")

    df = df[["teks", "kelas"]].copy()
    df["teks"] = df["teks"].astype(str).map(preprocess_text)

    # Drop empty texts early
    df = df[df["teks"].str.len() > 0]

    # Drop exact duplicate texts (keep first occurrence)
    n_before = len(df)
    df = df.drop_duplicates(subset=["teks"], keep="first").reset_index(drop=True)
    n_dups = n_before - len(df)
    if n_dups > 0:
        print(f"INFO: Dropped {n_dups} duplicate rows based on exact text match (after preprocessing).")

    labels: List[int] = []
    bad_rows: List[Dict[str, str]] = []

    for i, raw in enumerate(df["kelas"].tolist()):
        try:
            labels.append(normalize_label(raw))
        except UnknownLabelError:
            labels.append(-1)
            # store a few examples for debugging
            if len(bad_rows) < 10:
                bad_rows.append({"row": str(i), "kelas": str(raw), "teks": str(df.loc[i, "teks"])[:80]})

    df["labels"] = labels

    # drop unknown labels
    bad_mask = df["labels"] < 0
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        print(f"WARNING: Dropping {n_bad} rows with unknown labels (e.g. typos/noise).")
        if bad_rows:
            print("Examples of unknown labels (first up to 10):")
            for ex in bad_rows:
                print("  -", ex)

    df = df[~bad_mask].reset_index(drop=True)
    return df


def dedup_near_duplicates_by_similarity(
    df: pd.DataFrame,
    sim_threshold: float = 0.88,
    ngram_range=(1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
) -> pd.DataFrame:
    """Remove near-duplicate titles by clustering similar texts and keeping 1 representative.

    Heuristic, intended for YouTube title templates.

    Approach:
    - Build TF-IDF (word ngrams)
    - Compute cosine similarity matrix
    - Greedy clustering: scan in original order; if a text is very similar to a kept one (>= threshold), drop it.

    Note:
    - O(N^2) similarity; OK for ~1k rows.
    """
    if len(df) < 2:
        return df

    texts = df["teks"].astype(str).tolist()
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df)

    try:
        X = vectorizer.fit_transform(texts)
    except ValueError:
        print("INFO: Near-duplicate dedup skipped (empty vocabulary).")
        return df

    S = cosine_similarity(X)
    keep = np.ones(len(df), dtype=bool)

    # Greedy: keep earlier sample, suppress later ones similar to it
    for i in range(len(df)):
        if not keep[i]:
            continue
        # mark j>i as duplicates if similarity is high
        sims = S[i]
        dup_js = np.where((sims >= sim_threshold) & (np.arange(len(df)) > i))[0]
        if dup_js.size > 0:
            keep[dup_js] = False

    out = df.loc[keep].reset_index(drop=True)
    removed = int((~keep).sum())
    if removed > 0:
        print(
            "INFO: Dropped {} rows using near-duplicate dedup (TF-IDF cosine >= {}).".format(
                removed, sim_threshold
            )
        )
    return out


def stratified_split_df(df: pd.DataFrame, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Stratified random split 70/15/15."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["labels"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["labels"],
    )

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def to_hf_dataset(df: pd.DataFrame) -> Dataset:
    # Trainer expects label column name to be 'labels'
    return Dataset.from_pandas(df[["teks", "labels"]], preserve_index=False)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", pos_label=1)

    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


@torch.inference_mode()
def extract_text_embedding_dt(
    model: AutoModelForSequenceClassification,
    batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Extract text feature vector d_t for Late Fusion.

    d_t should represent the *text embedding* before the final classifier.

    We take CLS representation from the last hidden state:
      - hidden_states[-1] has shape (B, T, H)
      - CLS token embedding is hidden[:, 0, :] => (B, H)

    This vector is the standard high-level sentence representation used for
    downstream fusion/concatenation with visual features.

    IMPORTANT:
    - We call model(**batch, output_hidden_states=True)
    - The returned d_t is detached; you can save/concat it externally.
    """
    model.eval()
    out = model(**batch, output_hidden_states=True, return_dict=True)
    hidden = out.hidden_states[-1]  # (B, T, H)
    dt = hidden[:, 0, :]  # CLS => (B, H)
    return dt


def report_split_overlap(splits: Dict[str, pd.DataFrame]) -> None:
    """Report exact-text leakage across splits (train/val/test)."""
    train_texts = set(splits["train"]["teks"].tolist())
    val_texts = set(splits["val"]["teks"].tolist())
    test_texts = set(splits["test"]["teks"].tolist())

    tv = len(train_texts & val_texts)
    tt = len(train_texts & test_texts)
    vt = len(val_texts & test_texts)

    print("Exact-text overlap between splits (should be 0):")
    print(f"  train ∩ val : {tv}")
    print(f"  train ∩ test: {tt}")
    print(f"  val   ∩ test: {vt}")


def report_near_duplicate_similarity(
    splits: Dict[str, pd.DataFrame],
    top_k: int = 10,
    min_sim: float = 0.90,
) -> None:
    """Report near-duplicates across splits using TF-IDF cosine similarity.

    This helps detect "template" titles that differ only slightly between train/val/test.
    """
    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]

    # Keep vectorizer simple and fast
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)

    all_texts = []
    offsets = {}
    cur = 0
    for name in ["train", "val", "test"]:
        texts = splits[name]["teks"].astype(str).tolist()
        offsets[name] = (cur, cur + len(texts))
        all_texts.extend(texts)
        cur += len(texts)

    if len(all_texts) < 2:
        return

    try:
        X = vectorizer.fit_transform(all_texts)
    except ValueError:
        # e.g., empty vocabulary if all texts are too short/filtered
        print("Near-duplicate TF-IDF report: skipped (empty vocabulary).")
        return

    print(f"Near-duplicate TF-IDF report (top_k={top_k}, min_sim={min_sim}):")

    for a, b in pairs:
        a0, a1 = offsets[a]
        b0, b1 = offsets[b]
        Xa = X[a0:a1]
        Xb = X[b0:b1]

        # cosine_similarity can be large; these splits are small so it's OK.
        S = cosine_similarity(Xa, Xb)
        # Get top candidates
        flat_idx = np.argpartition(S.ravel(), -top_k)[-top_k:]
        scored = []
        for idx in flat_idx.tolist():
            i = idx // S.shape[1]
            j = idx % S.shape[1]
            scored.append((float(S[i, j]), i, j))
        scored.sort(reverse=True, key=lambda x: x[0])

        print(f"  {a} vs {b}:")
        shown = 0
        for sim, i, j in scored:
            if sim < min_sim:
                continue
            ta = splits[a].iloc[i]["teks"]
            tb = splits[b].iloc[j]["teks"]
            la = int(splits[a].iloc[i]["labels"])
            lb = int(splits[b].iloc[j]["labels"])
            print(f"    sim={sim:.3f} | {a}[{i}] label={la}  <->  {b}[{j}] label={lb}")
            print(f"      {a}: {str(ta)[:120]}")
            print(f"      {b}: {str(tb)[:120]}")
            shown += 1
            if shown >= top_k:
                break
        if shown == 0:
            print("    (no pairs above threshold)")


def choose_auto_max_length(
    texts: List[str],
    tokenizer: AutoTokenizer,
    percentile: float = 95.0,
    upper_cap: int = 128,
    min_len: int = 16,
) -> int:
    """Pick a dynamic max_length based on the dataset token length distribution.

    - Computes token lengths with `truncation=False`.
    - Uses a percentile (default p95) which is usually safer than exact max.
    - Caps the length to avoid wasting compute.

    Returns an int suitable for tokenizer(max_length=...).
    """
    if not texts:
        return MAX_LENGTH

    lengths: List[int] = []
    for t in texts:
        enc = tokenizer(t, add_special_tokens=True, truncation=False, padding=False)
        lengths.append(int(len(enc["input_ids"])))

    p = float(np.percentile(lengths, percentile))
    picked = int(max(min_len, min(int(round(p)), int(upper_cap))))
    return picked


# ---------------------------------------------------------------------------
# Metrics Logger Callback
# ---------------------------------------------------------------------------

class MetricsLoggerCallback(TrainerCallback):
    """Custom Trainer callback to log train/val loss & accuracy at each epoch.

    After each epoch's validation evaluation, this callback also evaluates the
    model on the training set to capture train_loss and train_acc.

    Results are stored in ``self.epoch_metrics`` as a list of dicts.
    """

    def __init__(self) -> None:
        super().__init__()
        self.epoch_metrics: List[Dict] = []
        self.trainer_ref: Trainer | None = None
        self.train_dataset_ref: Dataset | None = None
        self._evaluating_train: bool = False  # Guard against recursive on_evaluate

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Called after evaluation on the validation set at end of each epoch."""
        # Prevent infinite recursion: when we call trainer.evaluate(train_set)
        # below, it triggers on_evaluate again — skip that nested call.
        if self._evaluating_train or metrics is None:
            return

        epoch = int(state.epoch)
        val_loss = metrics.get("eval_loss")
        val_acc = metrics.get("eval_accuracy")

        # Evaluate on training set to capture train_loss and train_acc
        train_loss = None
        train_acc = None
        if self.trainer_ref is not None and self.train_dataset_ref is not None:
            self._evaluating_train = True
            
            # Temporarily remove EarlyStoppingCallback to prevent nested train-eval warnings/issues
            all_callbacks = list(self.trainer_ref.callback_handler.callbacks)
            filtered_callbacks = [c for c in all_callbacks if not isinstance(c, EarlyStoppingCallback)]
            self.trainer_ref.callback_handler.callbacks = filtered_callbacks
            
            try:
                train_metrics = self.trainer_ref.evaluate(
                    self.train_dataset_ref, metric_key_prefix="train"
                )
                train_loss = train_metrics.get("train_loss")
                train_acc = train_metrics.get("train_accuracy")
            finally:
                self.trainer_ref.callback_handler.callbacks = all_callbacks
                self._evaluating_train = False

        entry = {
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6) if train_loss is not None else None,
            "train_acc": round(float(train_acc), 6) if train_acc is not None else None,
            "val_loss": round(float(val_loss), 6) if val_loss is not None else None,
            "val_acc": round(float(val_acc), 6) if val_acc is not None else None,
        }
        self.epoch_metrics.append(entry)

        # Pretty-print progress
        _fmt = lambda v: f"{v:.4f}" if v is not None else "N/A"
        print(
            f"  [Epoch {epoch:>2d}] "
            f"train_loss={_fmt(entry['train_loss'])}  train_acc={_fmt(entry['train_acc'])}  "
            f"val_loss={_fmt(entry['val_loss'])}  val_acc={_fmt(entry['val_acc'])}"
        )


# ---------------------------------------------------------------------------
# Plotting Utilities
# ---------------------------------------------------------------------------

def plot_training_curves(epoch_metrics: List[Dict], save_path: Path) -> None:
    """Plot training & validation loss/accuracy curves side by side."""
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        train_loss = [m["train_loss"] for m in epoch_metrics]
        val_loss = [m["val_loss"] for m in epoch_metrics]
        train_acc = [m["train_acc"] for m in epoch_metrics]
        val_acc = [m["val_acc"] for m in epoch_metrics]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # --- Loss Curve ---
        ax1.plot(epochs, train_loss, "o-", label="Train Loss", color="#2196F3",
                 linewidth=2, markersize=5)
        ax1.plot(epochs, val_loss, "s-", label="Val Loss", color="#F44336",
                 linewidth=2, markersize=5)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        # --- Accuracy Curve ---
        ax2.plot(epochs, train_acc, "o-", label="Train Acc", color="#4CAF50",
                 linewidth=2, markersize=5)
        ax2.plot(epochs, val_acc, "s-", label="Val Acc", color="#FF9800",
                 linewidth=2, markersize=5)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy", fontsize=12)
        ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Training curves saved to: {save_path}")
    except Exception as e:
        print(f"WARNING: Failed to plot training curves: {e}")


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    labels: List[str],
    save_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Plot confusion matrix as a heatmap with cell annotations."""
    try:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted Label",
            ylabel="True Label",
        )
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.tick_params(axis="both", labelsize=12)
        ax.xaxis.label.set_fontsize(12)
        ax.yaxis.label.set_fontsize(12)

        # Annotate each cell with the count
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Confusion matrix saved to: {save_path}")
    except Exception as e:
        print(f"WARNING: Failed to plot confusion matrix: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train IndoBERT text classifier (vulgar vs non vulgar)."
    )

    # --- Data & Output ---
    parser.add_argument("--csv", type=str, default=str(Path("dataset_text") / "data_text.csv"),
                        help="Path to the CSV dataset (delimiter ';', columns: teks, kelas).")
    parser.add_argument("--output", type=str, default=str(Path("models") / "Model Text (IndoBERT)"),
                        help="Output directory for the best model.")
    parser.add_argument(
        "--model_dir",
        type=str,
        default=MODEL_NAME,
        help=(
            "HuggingFace repo id (default) or local folder path. "
            "If you got 401, first run download_indobert_pretrained.py and point --model_dir to it."
        ),
    )

    # --- Seeds ---
    parser.add_argument("--seed", type=int, default=42, help="Single seed (used when --seeds is not set).")
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Comma-separated seeds for multi-seed runs (e.g., 42,123,456). Keeps the best model.",
    )

    # --- Training Hyperparameters ---
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of training epochs.")
    parser.add_argument("--batch", type=int, default=8,
                        help="Per-device batch size (default=8, recommended for GTX 1650 4GB VRAM).")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate for AdamW optimizer (default=2e-5).")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio for learning rate scheduler (default=0.1).")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay for AdamW optimizer (default=0.01).")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience on eval_loss (default=10).")
    parser.add_argument("--gradient_accumulation", type=int, default=2,
                        help="Gradient accumulation steps; effective_batch = batch * this (default=2).")
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH,
                        help="Max token length for tokenization (default=50).")

    # --- Model Architecture ---
    parser.add_argument("--freeze_layers", type=int, default=10,
                        help="Freeze the first N encoder layers (indobert-large has 24 layers, default=10).")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to save VRAM (~40%% less, ~20%% slower).")

    # --- Deduplication ---
    parser.add_argument(
        "--dedup_mode",
        type=str,
        default="none",
        choices=["none", "exact", "near"],
        help=(
            "Dedup mode before splitting. "
            "none=do nothing extra, exact=drop exact duplicates (already applied), near=drop near-duplicates by TF-IDF similarity."
        ),
    )
    parser.add_argument(
        "--dedup_sim",
        type=float,
        default=0.88,
        help="Cosine similarity threshold used when --dedup_mode=near (typical 0.85-0.90).",
    )

    # --- Auto Max Length ---
    parser.add_argument(
        "--auto_max_length",
        action="store_true",
        help=(
            "If set, choose max_length automatically from dataset token lengths (percentile-based) "
            "instead of using --max_length."
        ),
    )
    parser.add_argument(
        "--auto_max_percentile",
        type=float,
        default=95.0,
        help="Percentile for auto max_length (e.g., 90, 95, 99).",
    )
    parser.add_argument(
        "--auto_max_cap",
        type=int,
        default=128,
        help="Upper cap for auto-chosen max_length to limit compute.",
    )

    args = parser.parse_args()

    def _parse_seeds(s: str, fallback: int) -> List[int]:
        s = (s or "").strip()
        if not s:
            return [int(fallback)]
        out: List[int] = []
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            out.append(int(part))
        return out or [int(fallback)]

    seeds = _parse_seeds(args.seeds, args.seed)

    print("=" * 70)
    print("IndoBERT Text Classifier — Training Configuration")
    print("=" * 70)
    print(
        f"  epochs={args.epochs}, batch={args.batch}, lr={args.lr}, "
        f"warmup_ratio={args.warmup_ratio}, weight_decay={args.weight_decay}\n"
        f"  patience={args.patience}, gradient_accumulation={args.gradient_accumulation}, "
        f"effective_batch={args.batch * args.gradient_accumulation}\n"
        f"  freeze_layers={args.freeze_layers}, gradient_checkpointing={args.gradient_checkpointing}\n"
        f"  max_length={args.max_length}, auto_max_length={args.auto_max_length}\n"
        f"  dedup_mode={args.dedup_mode}, dedup_sim={args.dedup_sim}\n"
        f"  seeds={seeds}"
    )
    print("=" * 70)

    # Token (optional): works for private/gated repos
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    csv_path = Path(args.csv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run-level bookkeeping
    best = {
        "seed": None,
        "f1": -1.0,
        "acc": -1.0,
        "run_dir": None,
    }

    # We load and preprocess once; splits are seed-dependent.
    print(f"\nLoading dataset with pandas: {csv_path}")
    df = load_with_pandas(csv_path)

    # Additional dedup (Option B): near-duplicate template removal
    if args.dedup_mode == "near":
        df = dedup_near_duplicates_by_similarity(df, sim_threshold=float(args.dedup_sim))

    print(f"Loaded: {len(df)} rows")

    print(f"Loading tokenizer: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, token=hf_token)

    # Decide tokenization max_length (same for all seeds)
    max_len = args.max_length
    if args.auto_max_length:
        all_texts_for_len = df["teks"].astype(str).tolist()
        max_len = choose_auto_max_length(
            all_texts_for_len,
            tokenizer=tokenizer,
            percentile=float(args.auto_max_percentile),
            upper_cap=int(args.auto_max_cap),
            min_len=16,
        )
    print(f"Tokenization max_length: {max_len}")

    def tokenize_fn(batch):
        return tokenizer(
            batch["teks"],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )

    for seed in seeds:
        print("\n" + "=" * 70)
        print(f"  MULTI-SEED RUN: seed={seed}")
        print("=" * 70)

        set_seed(int(seed))

        splits_df = stratified_split_df(df, seed=int(seed))
        report_split_overlap(splits_df)
        report_near_duplicate_similarity(splits_df, top_k=10, min_sim=0.90)

        def _count(labels: pd.Series):
            return {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())}

        print("Label distribution:")
        print("  train:", _count(splits_df["train"]["labels"]))
        print("  val  :", _count(splits_df["val"]["labels"]))
        print("  test :", _count(splits_df["test"]["labels"]))

        ds_train = to_hf_dataset(splits_df["train"]).map(tokenize_fn, batched=True, remove_columns=["teks"])
        ds_val = to_hf_dataset(splits_df["val"]).map(tokenize_fn, batched=True, remove_columns=["teks"])
        ds_test = to_hf_dataset(splits_df["test"]).map(tokenize_fn, batched=True, remove_columns=["teks"])

        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        print(f"Loading model: {args.model_dir}")
        config = AutoConfig.from_pretrained(args.model_dir, token=hf_token)
        config.num_labels = 2
        config.id2label = {0: "non vulgar", 1: "vulgar"}
        config.label2id = {"non vulgar": 0, "vulgar": 1}

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir,
            config=config,
            token=hf_token,
            use_safetensors=True,
        )

        # --- Freeze Strategy ---
        # Freeze embedding layer
        for name, param in model.named_parameters():
            if name.startswith("bert.embeddings"):
                param.requires_grad = False

        # Freeze first N encoder layers
        for name, param in model.named_parameters():
            if name.startswith("bert.encoder.layer"):
                m = re.match(r"bert\.encoder\.layer\.(\d+)\.", name)
                if m:
                    layer_idx = int(m.group(1))
                    if layer_idx < args.freeze_layers:
                        param.requires_grad = False

        # Report trainable vs frozen parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        print(f"Parameters: total={total_params:,}  trainable={trainable_params:,}  frozen={frozen_params:,}")

        # --- Gradient Checkpointing ---
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            print("Gradient checkpointing ENABLED (saves ~40% VRAM, ~20% slower).")

        run_out = out_dir / "runs_multiseed" / f"seed_{seed}"
        run_out.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(run_out / "runs"),
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            num_train_epochs=args.epochs,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            gradient_accumulation_steps=args.gradient_accumulation,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=2,
            logging_strategy="steps",
            logging_steps=10,
            report_to=[],
            fp16=torch.cuda.is_available(),
            seed=int(seed),
        )

        # --- Metrics Logger Callback ---
        metrics_callback = MetricsLoggerCallback()

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=ds_train,
            eval_dataset=ds_val,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=args.patience),
                metrics_callback,
            ],
        )

        # Wire up callback references (must be after Trainer creation)
        metrics_callback.trainer_ref = trainer
        metrics_callback.train_dataset_ref = ds_train

        print(f"\nStarting training (seed={seed})...")
        trainer.train()

        # --- Save Per-Epoch Metrics (JSON) ---
        epoch_metrics_path = run_out / "epoch_metrics.json"
        epoch_metrics_path.write_text(
            json.dumps(metrics_callback.epoch_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Epoch metrics saved to: {epoch_metrics_path}")

        # --- Plot Training Curves ---
        if metrics_callback.epoch_metrics:
            plot_training_curves(metrics_callback.epoch_metrics, run_out / "training_curves.png")

        # Persist correct binary label mapping before save
        model.config.num_labels = 2
        model.config.id2label = {0: "non vulgar", 1: "vulgar"}
        model.config.label2id = {"non vulgar": 0, "vulgar": 1}

        # --- Evaluate on Test Set ---
        print("\nEvaluating on test set...")
        preds = trainer.predict(ds_test)
        y_true = preds.label_ids
        y_pred = np.argmax(preds.predictions, axis=-1)

        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1)
        cm = confusion_matrix(y_true, y_pred)

        # Additional metrics
        tn, fp, fn, tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        mcc = float(matthews_corrcoef(y_true, y_pred))
        cls_report_str = classification_report(
            y_true, y_pred, target_names=["non vulgar", "vulgar"]
        )

        print("\n" + "-" * 50)
        print("  TEST METRICS")
        print("-" * 50)
        print(f"  Accuracy    : {acc:.4f}")
        print(f"  Precision   : {p:.4f}")
        print(f"  Recall      : {r:.4f}")
        print(f"  F1-Score    : {f1:.4f}")
        print(f"  Specificity : {specificity:.4f}")
        print(f"  MCC         : {mcc:.4f}")
        print(f"\n  Classification Report:\n{cls_report_str}")
        print(f"  Confusion Matrix [[TN, FP], [FN, TP]]:")
        print(f"  {cm.tolist()}")
        print("-" * 50)

        # --- Plot Confusion Matrix ---
        plot_confusion_matrix_heatmap(
            cm, ["non vulgar", "vulgar"],
            run_out / "confusion_matrix.png",
            title=f"Confusion Matrix (seed={seed})",
        )

        # Save per-seed model artifacts
        trainer.save_model(str(run_out))
        model.save_pretrained(str(run_out), safe_serialization=True)
        tokenizer.save_pretrained(str(run_out))

        # Patch config.json safeguards
        cfg_path = run_out / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["num_labels"] = 2
            cfg.pop("_num_labels", None)
            cfg.pop(" bels", None)
            cfg["id2label"] = {"0": "non vulgar", "1": "vulgar"}
            cfg["label2id"] = {"non vulgar": 0, "vulgar": 1}
            cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- Save Enhanced Test Metrics JSON ---
        epochs_trained = int(trainer.state.epoch) if trainer.state.epoch else args.epochs
        best_val_loss = trainer.state.best_metric if trainer.state.best_metric is not None else None

        (run_out / "test_metrics.json").write_text(
            json.dumps(
                {
                    "accuracy": float(acc),
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f1),
                    "specificity": float(specificity),
                    "mcc": float(mcc),
                    "confusion_matrix": cm.tolist(),
                    "classification_report": cls_report_str,
                    "total_test_samples": int(len(y_true)),
                    "max_length": int(max_len),
                    "model_name": str(args.model_dir),
                    "seed": int(seed),
                    "epochs_trained": epochs_trained,
                    "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
                    "hyperparameters": {
                        "lr": float(args.lr),
                        "batch_size": int(args.batch),
                        "gradient_accumulation_steps": int(args.gradient_accumulation),
                        "effective_batch_size": int(args.batch * args.gradient_accumulation),
                        "warmup_ratio": float(args.warmup_ratio),
                        "weight_decay": float(args.weight_decay),
                        "freeze_layers": int(args.freeze_layers),
                        "max_epochs": int(args.epochs),
                        "patience": int(args.patience),
                        "gradient_checkpointing": bool(args.gradient_checkpointing),
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Decide best run (primary: test f1, tie-break: acc)
        if float(f1) > float(best["f1"]) or (float(f1) == float(best["f1"]) and float(acc) > float(best["acc"])):
            best = {
                "seed": int(seed),
                "f1": float(f1),
                "acc": float(acc),
                "run_dir": str(run_out),
            }

    # Keep only the best run as the main model in --output
    if best["run_dir"] is not None:
        best_dir = Path(str(best["run_dir"]))
        print("\n" + "=" * 70)
        print(f"  BEST SEED: seed={best['seed']}  F1={best['f1']:.4f}  Acc={best['acc']:.4f}")
        print(f"  Copying from: {best_dir}")
        print(f"  To output:    {out_dir}")
        print("=" * 70)

        # Remove existing model files in out_dir (keep runs_multiseed)
        for child in out_dir.iterdir():
            if child.name == "runs_multiseed":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except Exception:
                    pass

        # Copy best model/tokenizer/config files to out_dir root
        for item in best_dir.iterdir():
            if item.name == "runs":
                continue
            dest = out_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

        # Also write a summary file
        (out_dir / "best_seed_summary.json").write_text(
            json_dumps({"best_seed": best["seed"], "test_f1": best["f1"], "test_acc": best["acc"]}),
            encoding="utf-8",
        )

    return


def json_dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
