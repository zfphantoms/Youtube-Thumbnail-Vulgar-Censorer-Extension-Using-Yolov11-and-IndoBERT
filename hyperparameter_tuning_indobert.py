"""Hyperparameter Tuning — IndoBERT Text Classifier.

Melakukan Grid Search atas kombinasi:
  - Batch Size  : 8, 16 (effective, via gradient accumulation)
  - Learning Rate: 1e-5, 2e-5, 5e-5

Semua eksperimen menggunakan data split yang SAMA (seed tetap) agar hasilnya
comparable secara adil (apple-to-apple comparison).

Hyperparameter lain yang TIDAK di-tuning (tetap/fixed):
  - Optimizer       : AdamW
  - Weight Decay    : 0.01
  - Warmup Ratio    : 0.1
  - Max Epochs      : 30 (dikurangi dari 50 untuk efisiensi tuning)
  - Patience         : 7  (early stopping)
  - Freeze Layers   : 10
  - Max Length       : 50
  - Gradient Checkpointing : ON (untuk hemat VRAM)

Output:
  - Per-kombinasi: model weights, metrics JSON, training curves
  - Ringkasan: tabel perbandingan, heatmap, JSON keseluruhan

Cara menjalankan (PowerShell, venv aktif):
  python hyperparameter_tuning_indobert.py
  python hyperparameter_tuning_indobert.py --csv dataset_text/data_text.csv
  python hyperparameter_tuning_indobert.py --epochs 20 --patience 5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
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


# ===========================================================================
# Konstanta & Konfigurasi
# ===========================================================================

MODEL_NAME = "indobenchmark/indobert-large-p2"
MAX_LENGTH = 50
PHYSICAL_BATCH_SIZE = 8  # Ukuran batch fisik yang aman untuk 4GB VRAM

LABEL_MAP = {
    "vulgar": 1,
    "non vulgar": 0,
    "nonvulgar": 0,
    "non-vulgar": 0,
    "non_vulgar": 0,
}

# Grid Search: Kombinasi yang akan diuji
BATCH_SIZES = [8, 16]  # Effective batch size (via gradient accumulation)
LEARNING_RATES = [1e-5, 2e-5, 5e-5]


# ===========================================================================
# Preprocessing (reuse dari train_indobert_text.py)
# ===========================================================================

_url_re = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_clean_re = re.compile(r"[^0-9a-zA-Z_\s]", flags=re.UNICODE)
_ws_re = re.compile(r"\s+", flags=re.UNICODE)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_text(text: str) -> str:
    if text is None:
        return ""
    t = str(text).lower()
    t = _url_re.sub(" ", t)
    t = _clean_re.sub(" ", t)
    t = _ws_re.sub(" ", t).strip()
    return t


def normalize_label(label: str) -> int:
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return -1
    k = str(label).strip().lower()
    k = _ws_re.sub(" ", k).strip()
    k = k.replace("nonvulgar", "non vulgar")
    k = k.replace("non-vulgar", "non vulgar")
    k = k.replace("non_vulgar", "non vulgar")
    return LABEL_MAP.get(k, -1)


def load_dataset_csv(csv_path: Path) -> pd.DataFrame:
    """Load dan preprocess CSV dataset."""
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8", engine="python")
    if "teks" not in df.columns or "kelas" not in df.columns:
        raise ValueError(f"CSV harus punya kolom 'teks' dan 'kelas'. Ditemukan: {list(df.columns)}")

    df = df[["teks", "kelas"]].copy()
    df["teks"] = df["teks"].astype(str).map(preprocess_text)
    df = df[df["teks"].str.len() > 0]

    # Drop exact duplicates
    n_before = len(df)
    df = df.drop_duplicates(subset=["teks"], keep="first").reset_index(drop=True)
    n_dups = n_before - len(df)
    if n_dups > 0:
        print(f"INFO: Dropped {n_dups} duplicate rows.")

    df["labels"] = df["kelas"].map(normalize_label)
    df = df[df["labels"] >= 0].reset_index(drop=True)
    return df


def stratified_split_df(df: pd.DataFrame, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Stratified split 70/15/15."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["labels"],
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["labels"],
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def to_hf_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(df[["teks", "labels"]], preserve_index=False)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1
    )
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ===========================================================================
# Metrics Logger Callback
# ===========================================================================

class MetricsLoggerCallback(TrainerCallback):
    """Log train/val loss & accuracy per epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch_metrics: List[Dict] = []
        self.trainer_ref: Trainer | None = None
        self.train_dataset_ref: Dataset | None = None
        self._evaluating_train: bool = False

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self._evaluating_train or metrics is None:
            return

        epoch = int(state.epoch)
        val_loss = metrics.get("eval_loss")
        val_acc = metrics.get("eval_accuracy")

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

        _fmt = lambda v: f"{v:.4f}" if v is not None else "N/A"
        print(
            f"  [Epoch {epoch:>2d}] "
            f"train_loss={_fmt(entry['train_loss'])}  train_acc={_fmt(entry['train_acc'])}  "
            f"val_loss={_fmt(entry['val_loss'])}  val_acc={_fmt(entry['val_acc'])}"
        )


# ===========================================================================
# Plotting
# ===========================================================================

def plot_training_curves(epoch_metrics: List[Dict], save_path: Path, title: str = "") -> None:
    """Plot training & validation loss/accuracy curves."""
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        train_loss = [m["train_loss"] for m in epoch_metrics]
        val_loss = [m["val_loss"] for m in epoch_metrics]
        train_acc = [m["train_acc"] for m in epoch_metrics]
        val_acc = [m["val_acc"] for m in epoch_metrics]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(epochs, train_loss, "o-", label="Train Loss", color="#2196F3", linewidth=2, markersize=5)
        ax1.plot(epochs, val_loss, "s-", label="Val Loss", color="#F44336", linewidth=2, markersize=5)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title(f"Loss Curve{' — ' + title if title else ''}", fontsize=13, fontweight="bold")
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, train_acc, "o-", label="Train Acc", color="#4CAF50", linewidth=2, markersize=5)
        ax2.plot(epochs, val_acc, "s-", label="Val Acc", color="#FF9800", linewidth=2, markersize=5)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy", fontsize=12)
        ax2.set_title(f"Accuracy Curve{' — ' + title if title else ''}", fontsize=13, fontweight="bold")
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"WARNING: Gagal plot training curves: {e}")


def plot_heatmap(results: List[Dict], save_path: Path, metric_key: str = "f1") -> None:
    """Plot heatmap Batch Size vs Learning Rate."""
    try:
        batch_sizes = sorted(set(r["batch_size"] for r in results))
        learning_rates = sorted(set(r["learning_rate"] for r in results))

        matrix = np.full((len(batch_sizes), len(learning_rates)), np.nan)
        for r in results:
            i = batch_sizes.index(r["batch_size"])
            j = learning_rates.index(r["learning_rate"])
            matrix[i, j] = r.get(metric_key, 0.0)

        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=metric_key.upper())

        lr_labels = [f"{lr:.0e}" for lr in learning_rates]
        ax.set_xticks(range(len(learning_rates)))
        ax.set_xticklabels(lr_labels, fontsize=11)
        ax.set_yticks(range(len(batch_sizes)))
        ax.set_yticklabels([str(b) for b in batch_sizes], fontsize=11)
        ax.set_xlabel("Learning Rate", fontsize=13, fontweight="bold")
        ax.set_ylabel("Batch Size (Effective)", fontsize=13, fontweight="bold")
        ax.set_title(
            f"Hyperparameter Tuning Heatmap — {metric_key.upper()} Score\n"
            f"IndoBERT Text Classifier (Vulgar vs Non-Vulgar)",
            fontsize=14, fontweight="bold", pad=15
        )

        # Annotate cells
        for i in range(len(batch_sizes)):
            for j in range(len(learning_rates)):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = "white" if val > 0.6 else "black"
                    ax.text(j, i, f"{val:.4f}", ha="center", va="center",
                            fontsize=12, fontweight="bold", color=color)

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Heatmap disimpan ke: {save_path}")
    except Exception as e:
        print(f"WARNING: Gagal plot heatmap: {e}")


def plot_comparison_bar(results: List[Dict], save_path: Path) -> None:
    """Plot bar chart perbandingan semua kombinasi."""
    try:
        # Sort by F1 descending
        sorted_res = sorted(results, key=lambda x: x.get("f1", 0), reverse=True)

        labels = [f"BS={r['batch_size']}\nLR={r['learning_rate']:.0e}" for r in sorted_res]
        f1_scores = [r.get("f1", 0) for r in sorted_res]
        acc_scores = [r.get("accuracy", 0) for r in sorted_res]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(max(12, len(labels) * 1.2), 7))
        bars1 = ax.bar(x - width / 2, f1_scores, width, label="F1-Score", color="#2196F3", alpha=0.85)
        bars2 = ax.bar(x + width / 2, acc_scores, width, label="Accuracy", color="#4CAF50", alpha=0.85)

        ax.set_xlabel("Kombinasi Hyperparameter", fontsize=12)
        ax.set_ylabel("Skor", fontsize=12)
        ax.set_title(
            "Perbandingan Hyperparameter Tuning — IndoBERT\n(Diurutkan berdasarkan F1-Score tertinggi)",
            fontsize=14, fontweight="bold", pad=15
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.1])
        ax.grid(True, axis="y", alpha=0.3)

        # Annotate bars
        for bar in bars1:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        for bar in bars2:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Bar chart perbandingan disimpan ke: {save_path}")
    except Exception as e:
        print(f"WARNING: Gagal plot bar chart: {e}")


# ===========================================================================
# Single Experiment Runner
# ===========================================================================

def run_single_experiment(
    *,
    batch_size: int,
    learning_rate: float,
    tokenizer: AutoTokenizer,
    ds_train: Dataset,
    ds_val: Dataset,
    ds_test: Dataset,
    data_collator,
    model_dir: str,
    run_output_dir: Path,
    epochs: int,
    patience: int,
    warmup_ratio: float,
    weight_decay: float,
    freeze_layers: int,
    max_length: int,
    seed: int,
    hf_token: str | None,
) -> Dict:
    """Jalankan satu eksperimen training dengan konfigurasi tertentu."""

    experiment_id = f"bs{batch_size}_lr{learning_rate:.0e}"
    run_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  EKSPERIMEN: Batch Size = {batch_size} | Learning Rate = {learning_rate:.0e}")
    print(f"  Output: {run_output_dir}")
    print(f"{'=' * 70}")

    # Hitung gradient accumulation
    physical_batch = min(PHYSICAL_BATCH_SIZE, batch_size)
    grad_accum = max(1, batch_size // physical_batch)
    effective_batch = physical_batch * grad_accum

    print(f"  Physical Batch: {physical_batch} | Grad Accumulation: {grad_accum} | Effective Batch: {effective_batch}")

    # Load model fresh untuk setiap eksperimen
    set_seed(seed)

    config = AutoConfig.from_pretrained(model_dir, token=hf_token)
    config.num_labels = 2
    config.id2label = {0: "non vulgar", 1: "vulgar"}
    config.label2id = {"non vulgar": 0, "vulgar": 1}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        config=config,
        token=hf_token,
        use_safetensors=True,
    )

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
                if layer_idx < freeze_layers:
                    param.requires_grad = False

    # Gradient checkpointing
    model.gradient_checkpointing_enable()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: total={total_params:,}  trainable={trainable_params:,}")

    training_args = TrainingArguments(
        output_dir=str(run_output_dir / "checkpoints"),
        learning_rate=learning_rate,
        per_device_train_batch_size=physical_batch,
        per_device_eval_batch_size=physical_batch,
        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        gradient_accumulation_steps=grad_accum,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        logging_strategy="steps",
        logging_steps=10,
        report_to=[],
        fp16=torch.cuda.is_available(),
        seed=seed,
    )

    metrics_callback = MetricsLoggerCallback()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=patience),
            metrics_callback,
        ],
    )

    metrics_callback.trainer_ref = trainer
    metrics_callback.train_dataset_ref = ds_train

    # Training
    start_time = time.time()
    try:
        trainer.train()
        training_success = True
    except Exception as e:
        print(f"  ❌ ERROR saat training: {e}")
        training_success = False

    elapsed = time.time() - start_time
    elapsed_min = elapsed / 60.0

    if not training_success:
        # Cleanup & return failed result
        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "status": "FAILED",
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "specificity": 0.0,
            "mcc": 0.0,
            "training_time_min": round(elapsed_min, 2),
            "epochs_trained": 0,
        }

    # Save epoch metrics
    epoch_metrics_path = run_output_dir / "epoch_metrics.json"
    epoch_metrics_path.write_text(
        json.dumps(metrics_callback.epoch_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Plot training curves
    if metrics_callback.epoch_metrics:
        plot_training_curves(
            metrics_callback.epoch_metrics,
            run_output_dir / "training_curves.png",
            title=f"BS={batch_size}, LR={learning_rate:.0e}"
        )

    # Evaluate on test set
    print(f"\n  Evaluasi pada test set...")
    preds = trainer.predict(ds_test)
    y_true = preds.label_ids
    y_pred = np.argmax(preds.predictions, axis=-1)

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred))

    epochs_trained = int(trainer.state.epoch) if trainer.state.epoch else epochs
    best_val_loss = trainer.state.best_metric if trainer.state.best_metric is not None else None

    print(f"\n  {'─' * 50}")
    print(f"  TEST METRICS (BS={batch_size}, LR={learning_rate:.0e})")
    print(f"  {'─' * 50}")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  Precision   : {p:.4f}")
    print(f"  Recall      : {r:.4f}")
    print(f"  F1-Score    : {f1:.4f}")
    print(f"  Specificity : {specificity:.4f}")
    print(f"  MCC         : {mcc:.4f}")
    print(f"  Training    : {elapsed_min:.1f} menit ({epochs_trained} epochs)")
    print(f"  {'─' * 50}")

    # Save test metrics
    result = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "effective_batch_size": effective_batch,
        "physical_batch_size": physical_batch,
        "gradient_accumulation": grad_accum,
        "status": "SUCCESS",
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "specificity": float(specificity),
        "mcc": float(mcc),
        "confusion_matrix": cm.tolist(),
        "training_time_min": round(elapsed_min, 2),
        "epochs_trained": epochs_trained,
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
    }

    (run_output_dir / "test_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    # Cleanup VRAM
    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter Tuning — IndoBERT Text Classifier (Grid Search: Batch Size × Learning Rate)"
    )

    parser.add_argument("--csv", type=str, default=str(Path("dataset_text") / "data_text.csv"),
                        help="Path ke CSV dataset (delimiter ';', kolom: teks, kelas).")
    parser.add_argument("--model_dir", type=str, default=MODEL_NAME,
                        help="HuggingFace model name atau path lokal.")
    parser.add_argument("--output", type=str, default=str(Path("runs") / "hyperparameter_tuning_indobert"),
                        help="Direktori output utama.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (sama untuk semua eksperimen).")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Max epochs per eksperimen (default=30, dikurangi untuk efisiensi).")
    parser.add_argument("--patience", type=int, default=7,
                        help="Early stopping patience (default=7).")
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--freeze_layers", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)

    # Opsional: override grid default
    parser.add_argument("--batch_sizes", type=str, default="8,16",
                        help="Comma-separated batch sizes to test (default: 8,16).")
    parser.add_argument("--learning_rates", type=str, default="1e-5,2e-5,5e-5",
                        help="Comma-separated learning rates to test (default: 1e-5,2e-5,5e-5).")

    args = parser.parse_args()

    # Parse grid
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",")]
    learning_rates = [float(x.strip()) for x in args.learning_rates.split(",")]
    total_experiments = len(batch_sizes) * len(learning_rates)

    print("=" * 70)
    print("🔬 HYPERPARAMETER TUNING — IndoBERT Text Classifier")
    print("=" * 70)
    print(f"  Batch Sizes    : {batch_sizes}")
    print(f"  Learning Rates : {[f'{lr:.0e}' for lr in learning_rates]}")
    print(f"  Total Kombinasi: {total_experiments}")
    print(f"  Epochs/run     : {args.epochs}")
    print(f"  Patience       : {args.patience}")
    print(f"  Seed           : {args.seed}")
    print(f"  Freeze Layers  : {args.freeze_layers}")
    print(f"  Max Length      : {args.max_length}")
    print("=" * 70)

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    # -----------------------------------------------------------------------
    # 1. Load dataset SEKALI (shared untuk semua eksperimen)
    # -----------------------------------------------------------------------
    csv_path = Path(args.csv)
    print(f"\nLoading dataset: {csv_path}")
    df = load_dataset_csv(csv_path)
    print(f"Loaded: {len(df)} rows")

    set_seed(args.seed)
    splits_df = stratified_split_df(df, seed=args.seed)

    def _count(labels):
        return {"non_vulgar(0)": int((labels == 0).sum()), "vulgar(1)": int((labels == 1).sum())}

    print("Label distribution:")
    print("  train:", _count(splits_df["train"]["labels"]))
    print("  val  :", _count(splits_df["val"]["labels"]))
    print("  test :", _count(splits_df["test"]["labels"]))

    # -----------------------------------------------------------------------
    # 2. Tokenizer & Tokenize SEKALI (max_length sama untuk semua)
    # -----------------------------------------------------------------------
    print(f"\nLoading tokenizer: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, token=hf_token)

    max_len = args.max_length
    print(f"Tokenization max_length: {max_len}")

    def tokenize_fn(batch):
        return tokenizer(
            batch["teks"],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )

    ds_train = to_hf_dataset(splits_df["train"]).map(tokenize_fn, batched=True, remove_columns=["teks"])
    ds_val = to_hf_dataset(splits_df["val"]).map(tokenize_fn, batched=True, remove_columns=["teks"])
    ds_test = to_hf_dataset(splits_df["test"]).map(tokenize_fn, batched=True, remove_columns=["teks"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # -----------------------------------------------------------------------
    # 3. Grid Search Loop
    # -----------------------------------------------------------------------
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict] = []
    experiment_num = 0
    total_start = time.time()

    for bs in batch_sizes:
        for lr in learning_rates:
            experiment_num += 1
            run_name = f"bs{bs}_lr{lr:.0e}"
            run_dir = out_dir / run_name

            print(f"\n\n{'#' * 70}")
            print(f"  EKSPERIMEN {experiment_num}/{total_experiments}")
            print(f"  Batch Size = {bs} | Learning Rate = {lr:.0e}")
            print(f"{'#' * 70}")

            result = run_single_experiment(
                batch_size=bs,
                learning_rate=lr,
                tokenizer=tokenizer,
                ds_train=ds_train,
                ds_val=ds_val,
                ds_test=ds_test,
                data_collator=data_collator,
                model_dir=args.model_dir,
                run_output_dir=run_dir,
                epochs=args.epochs,
                patience=args.patience,
                warmup_ratio=args.warmup_ratio,
                weight_decay=args.weight_decay,
                freeze_layers=args.freeze_layers,
                max_length=max_len,
                seed=args.seed,
                hf_token=hf_token,
            )

            all_results.append(result)

            # Save intermediate results (kalau crash di tengah jalan, data tidak hilang)
            (out_dir / "tuning_results_partial.json").write_text(
                json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8",
            )

    total_elapsed = (time.time() - total_start) / 60.0

    # -----------------------------------------------------------------------
    # 4. Ringkasan & Visualisasi
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 90)
    print("🏆 RINGKASAN HYPERPARAMETER TUNING — IndoBERT Text Classifier")
    print("=" * 90)

    # Sort by F1 descending
    sorted_results = sorted(all_results, key=lambda x: x.get("f1", 0), reverse=True)

    # Print table
    header = f"{'Rank':<5} {'Batch':<7} {'LR':<12} {'Accuracy':<10} {'Precision':<11} {'Recall':<10} {'F1':<10} {'MCC':<10} {'Time(min)':<10} {'Status':<8}"
    print(header)
    print("─" * 90)

    for rank, r in enumerate(sorted_results, 1):
        lr_str = f"{r['learning_rate']:.0e}"
        print(
            f"{rank:<5} "
            f"{r['batch_size']:<7} "
            f"{lr_str:<12} "
            f"{r.get('accuracy', 0):<10.4f} "
            f"{r.get('precision', 0):<11.4f} "
            f"{r.get('recall', 0):<10.4f} "
            f"{r.get('f1', 0):<10.4f} "
            f"{r.get('mcc', 0):<10.4f} "
            f"{r.get('training_time_min', 0):<10.1f} "
            f"{r.get('status', 'N/A'):<8}"
        )

    print("─" * 90)

    # Best configuration
    best = sorted_results[0]
    print(f"\n🥇 KONFIGURASI TERBAIK:")
    print(f"   Batch Size    = {best['batch_size']}")
    print(f"   Learning Rate = {best['learning_rate']:.0e}")
    print(f"   F1-Score      = {best.get('f1', 0):.4f}")
    print(f"   Accuracy      = {best.get('accuracy', 0):.4f}")
    print(f"   MCC           = {best.get('mcc', 0):.4f}")
    print(f"\n⏱️  Total waktu tuning: {total_elapsed:.1f} menit")
    print("=" * 90)

    # Save final results JSON
    final_output = {
        "timestamp": datetime.now().isoformat(),
        "total_experiments": total_experiments,
        "total_time_minutes": round(total_elapsed, 2),
        "grid_search_config": {
            "batch_sizes": batch_sizes,
            "learning_rates": learning_rates,
            "fixed_hyperparameters": {
                "optimizer": "AdamW",
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "max_epochs": args.epochs,
                "patience": args.patience,
                "freeze_layers": args.freeze_layers,
                "max_length": max_len,
                "gradient_checkpointing": True,
                "seed": args.seed,
            },
        },
        "best_configuration": {
            "batch_size": best["batch_size"],
            "learning_rate": best["learning_rate"],
            "f1_score": best.get("f1", 0),
            "accuracy": best.get("accuracy", 0),
        },
        "all_results": sorted_results,
    }

    final_json_path = out_dir / "tuning_results_final.json"
    final_json_path.write_text(
        json.dumps(final_output, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"\nHasil lengkap disimpan ke: {final_json_path}")

    # Save as CSV for easy Excel import
    csv_rows = []
    for rank, r in enumerate(sorted_results, 1):
        csv_rows.append({
            "Rank": rank,
            "Batch_Size": r["batch_size"],
            "Learning_Rate": r["learning_rate"],
            "Accuracy": round(r.get("accuracy", 0), 4),
            "Precision": round(r.get("precision", 0), 4),
            "Recall": round(r.get("recall", 0), 4),
            "F1_Score": round(r.get("f1", 0), 4),
            "Specificity": round(r.get("specificity", 0), 4),
            "MCC": round(r.get("mcc", 0), 4),
            "Training_Time_Min": round(r.get("training_time_min", 0), 2),
            "Epochs_Trained": r.get("epochs_trained", 0),
            "Status": r.get("status", "N/A"),
        })
    csv_df = pd.DataFrame(csv_rows)
    csv_path_out = out_dir / "tuning_results_table.csv"
    csv_df.to_csv(csv_path_out, index=False)
    print(f"Tabel CSV disimpan ke: {csv_path_out}")

    # Plot heatmaps
    successful = [r for r in all_results if r.get("status") == "SUCCESS"]
    if successful:
        plot_heatmap(successful, out_dir / "heatmap_f1.png", metric_key="f1")
        plot_heatmap(successful, out_dir / "heatmap_accuracy.png", metric_key="accuracy")
        plot_comparison_bar(successful, out_dir / "comparison_bar_chart.png")

    print(f"\n✅ HYPERPARAMETER TUNING SELESAI!")
    print(f"   Direktori output: {out_dir.resolve()}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
