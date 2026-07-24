"""IndoBERT + SVM experiment (YouTube title text).

Goal:
- Use IndoBERT as a feature extractor (CLS embedding) and train an SVM classifier.
- Optional: fine-tune ONLY the embedding layer of IndoBERT (word/token embeddings)
  using a small linear head for a few epochs, then freeze and train SVM on extracted features.

This is useful to test whether a simpler classifier generalizes better than a full NN head.

Data format (same as train_indobert_text.py):
- CSV delimiter ';'
- columns: teks, kelas
- kelas: 'vulgar' or 'non vulgar' (variants normalized)

Outputs:
- Saved SVM pipeline: models/Model Text (IndoBERT+SVM)/svm.joblib
- Metrics JSON + confusion matrix

Run examples (PowerShell, venv active):
  python .\train_indobert_svm.py --csv dataset_text\data_text_50pct_balanced_best.csv
  python .\train_indobert_svm.py --finetune_embeddings --ft_epochs 3 --svm_c 1.0

Notes:
- "Fine-tune only embeddings" is very constrained. It adapts token vectors but cannot learn
  deep compositional patterns; treat as an ablation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

try:
    import joblib
except Exception as e:  # pragma: no cover
    joblib = None


MODEL_NAME = "indobenchmark/indobert-large-p2"

_url_re = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_clean_re = re.compile(r"[^0-9a-zA-Z_\s]", flags=re.UNICODE)
_ws_re = re.compile(r"\s+", flags=re.UNICODE)


def set_seed(seed: int) -> None:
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
    """Return numeric label consistent with the rest of this project: vulgar=1, non vulgar=0."""
    if label is None or (isinstance(label, float) and np.isnan(label)):
        raise ValueError("Label missing")

    k = str(label).strip().lower()
    k = _ws_re.sub(" ", k).strip()
    k = k.replace("nonvulgar", "non vulgar")
    k = k.replace("non-vulgar", "non vulgar")
    k = k.replace("non_vulgar", "non vulgar")

    if k == "vulgar":
        return 1
    if k == "non vulgar":
        return 0
    raise ValueError(f"Unknown label: {label}")


def load_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";", engine="python", encoding="utf-8")
    if not {"teks", "kelas"}.issubset(df.columns):
        raise ValueError(f"CSV must have columns teks;kelas. Found: {list(df.columns)}")

    df = df[["teks", "kelas"]].copy()
    df["teks"] = df["teks"].astype(str).map(preprocess_text)
    df = df[df["teks"].str.len() > 0].copy()

    df["labels"] = df["kelas"].map(normalize_label)

    # remove exact duplicates on processed text
    df = df.drop_duplicates(subset=["teks"], keep="first").reset_index(drop=True)

    return df[["teks", "labels"]]


def stratified_split(df: pd.DataFrame, seed: int) -> Dict[str, pd.DataFrame]:
    train_df, tmp = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["labels"])
    val_df, test_df = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=tmp["labels"])
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


@torch.inference_mode()
def extract_cls_embeddings(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return (N, H) CLS embeddings from the last hidden state."""
    model.eval()
    feats = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, return_dict=True)
        last = out.last_hidden_state  # (B, T, H)
        cls = last[:, 0, :]  # (B, H)
        feats.append(cls.detach().cpu().numpy())

    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)


def finetune_only_embeddings(
    model_dir: str,
    tokenizer: AutoTokenizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_length: int,
    batch_size: int,
    lr: float,
    epochs: int,
    seed: int,
    device: torch.device,
    token: str | None,
    *,
    early_stop_patience: int = 5,
    early_stop_min_delta: float = 0.0,
) -> AutoModel:
    """Fine-tune *only* embedding layer using a temporary classification head.

    Implementation detail:
    - Load AutoModelForSequenceClassification
    - Freeze everything except bert.embeddings.*
    - Train on train_df, early-stop by val loss (simple)
    - Return the base encoder (AutoModel) with updated embeddings

    This is kept minimal to avoid depending on HF Trainer in this experiment.
    """
    set_seed(seed)

    # Some IndoBERT checkpoints ship with a 5-label id2label map.
    # If we pass num_labels=2 directly, Transformers warns about the mismatch.
    # Load config first and override label metadata.
    cfg = AutoConfig.from_pretrained(model_dir, token=token)
    cfg.num_labels = 2
    cfg.id2label = {0: "non_vulgar", 1: "vulgar"}
    cfg.label2id = {"non_vulgar": 0, "vulgar": 1}

    clf = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        config=cfg,
        token=token,
        use_safetensors=True,
        ignore_mismatched_sizes=True,
    )

    clf.to(device)

    # Freeze all
    for p in clf.parameters():
        p.requires_grad = False

    # Unfreeze embeddings
    for name, p in clf.named_parameters():
        if name.startswith("bert.embeddings"):
            p.requires_grad = True

    optim = torch.optim.AdamW([p for p in clf.parameters() if p.requires_grad], lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    def make_batches(df: pd.DataFrame):
        texts = df["teks"].tolist()
        labels = df["labels"].astype(int).tolist()
        for i in range(0, len(texts), batch_size):
            bt = texts[i : i + batch_size]
            bl = labels[i : i + batch_size]
            enc = tokenizer(
                bt,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            y = torch.tensor(bl, dtype=torch.long, device=device)
            yield enc, y

    best_val = float("inf")
    best_state = None
    patience_left = int(early_stop_patience)

    for ep in range(1, epochs + 1):
        clf.train()
        tr_losses = []
        for enc, y in make_batches(train_df):
            optim.zero_grad(set_to_none=True)
            out = clf(**enc, return_dict=True)
            loss = loss_fn(out.logits, y)
            loss.backward()
            optim.step()
            tr_losses.append(float(loss.detach().cpu()))

        # validation
        clf.eval()
        va_losses = []
        with torch.no_grad():
            for enc, y in make_batches(val_df):
                out = clf(**enc, return_dict=True)
                loss = loss_fn(out.logits, y)
                va_losses.append(float(loss.detach().cpu()))

        tr = float(np.mean(tr_losses)) if tr_losses else 0.0
        va = float(np.mean(va_losses)) if va_losses else 0.0
        print(f"[ft-emb] epoch {ep}/{epochs} train_loss={tr:.4f} val_loss={va:.4f}")

        # Early stopping on val loss
        improved = (best_val - va) > float(early_stop_min_delta)
        if improved:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
            patience_left = int(early_stop_patience)
        else:
            patience_left -= 1
            if early_stop_patience > 0:
                print(f"[ft-emb] no improvement. patience_left={patience_left}")
            if early_stop_patience > 0 and patience_left <= 0:
                print(
                    f"[ft-emb] early stopping triggered at epoch {ep}. best_val_loss={best_val:.4f}"
                )
                break

    if best_state is not None:
        clf.load_state_dict(best_state)

    # Return encoder with updated embeddings
    base = clf.bert
    base.eval()
    return base


def choose_auto_max_length(
    texts: List[str],
    tokenizer: AutoTokenizer,
    percentile: float = 95.0,
    upper_cap: int = 128,
    min_len: int = 16,
) -> int:
    """Pick a dynamic max_length based on dataset token lengths.

    Uses a percentile (default p95) instead of true max to avoid outliers.
    """
    if not texts:
        return 64

    lengths: List[int] = []
    for t in texts:
        enc = tokenizer(t, add_special_tokens=True, truncation=False, padding=False)
        lengths.append(int(len(enc["input_ids"])))  # type: ignore

    p = float(np.percentile(lengths, percentile))
    return int(max(min_len, min(int(round(p)), int(upper_cap))))


def main() -> int:
    if joblib is None:
        raise RuntimeError("joblib not available. Please install: pip install joblib")

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=str(Path("dataset_text") / "data_text.csv"))
    ap.add_argument("--model_dir", type=str, default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=42)

    # Tokenization length handling
    ap.add_argument("--max_length", type=int, default=64, help="Used only if --auto_max_length is not set.")
    ap.add_argument(
        "--auto_max_length",
        action="store_true",
        help="If set, choose max_length from dataset token lengths (percentile-based).",
    )
    ap.add_argument("--auto_max_percentile", type=float, default=95.0)
    ap.add_argument("--auto_max_cap", type=int, default=128)

    ap.add_argument("--batch", type=int, default=32)

    ap.add_argument("--finetune_embeddings", action="store_true", help="Fine-tune ONLY bert.embeddings before SVM.")
    ap.add_argument("--ft_epochs", type=int, default=3)
    ap.add_argument("--ft_lr", type=float, default=5e-5)

    # Early stopping for embedding fine-tune
    ap.add_argument(
        "--ft_early_stop_patience",
        type=int,
        default=5,
        help="Early stopping patience (epochs without improvement) for --finetune_embeddings. 0 disables.",
    )
    ap.add_argument(
        "--ft_early_stop_min_delta",
        type=float,
        default=0.0,
        help="Minimum val loss decrease to be considered an improvement.",
    )

    ap.add_argument("--svm_c", type=float, default=1.0)
    ap.add_argument("--out_dir", type=str, default=str(Path("models") / "Model Text (IndoBERT+SVM)"))
    args = ap.parse_args()

    set_seed(args.seed)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    df = load_df(Path(args.csv))
    splits = stratified_split(df, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading tokenizer:", args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, token=token)

    # Decide max_length
    if args.auto_max_length:
        all_texts = df["teks"].astype(str).tolist()
        max_len = choose_auto_max_length(
            all_texts,
            tokenizer=tokenizer,
            percentile=float(args.auto_max_percentile),
            upper_cap=int(args.auto_max_cap),
            min_len=16,
        )
    else:
        max_len = int(args.max_length)

    print(f"Tokenization max_length: {max_len} (auto={bool(args.auto_max_length)})")

    if args.finetune_embeddings:
        print("Fine-tuning ONLY embeddings layer...")
        encoder = finetune_only_embeddings(
            args.model_dir,
            tokenizer,
            splits["train"],
            splits["val"],
            max_length=max_len,
            batch_size=int(args.batch),
            lr=float(args.ft_lr),
            epochs=int(args.ft_epochs),
            seed=int(args.seed),
            device=device,
            token=token,
            early_stop_patience=int(args.ft_early_stop_patience),
            early_stop_min_delta=float(args.ft_early_stop_min_delta),
        )
        encoder.to(device)
    else:
        print("Using frozen IndoBERT encoder (no fine-tune)...")
        encoder = AutoModel.from_pretrained(args.model_dir, token=token, use_safetensors=True)
        encoder.to(device)
        encoder.eval()

    # Extract CLS features
    def featurize(split_name: str) -> Tuple[np.ndarray, np.ndarray]:
        sdf = splits[split_name]
        X = extract_cls_embeddings(
            model=encoder,
            tokenizer=tokenizer,
            texts=sdf["teks"].tolist(),
            max_length=max_len,
            batch_size=int(args.batch),
            device=device,
        )
        y = sdf["labels"].astype(int).to_numpy()
        return X, y

    print("Extracting features...")
    Xtr, ytr = featurize("train")
    Xva, yva = featurize("val")
    Xte, yte = featurize("test")

    # Train SVM
    print("Training LinearSVC...")
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("svm", LinearSVC(C=float(args.svm_c), class_weight="balanced", random_state=args.seed, max_iter=20000)),
        ]
    )
    clf.fit(Xtr, ytr)

    # Evaluate
    def eval_split(name: str, X: np.ndarray, y: np.ndarray) -> Dict:
        yp = clf.predict(X)
        acc = accuracy_score(y, yp)
        p, r, f1, _ = precision_recall_fscore_support(y, yp, average="binary", pos_label=1)
        cm = confusion_matrix(y, yp)
        return {
            "name": name,
            "accuracy": float(acc),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "confusion_matrix": cm.tolist(),
        }

    m_val = eval_split("val", Xva, yva)
    m_test = eval_split("test", Xte, yte)

    print("\nVAL metrics:", {k: m_val[k] for k in ["accuracy", "precision", "recall", "f1"]})
    print("TEST metrics:", {k: m_test[k] for k in ["accuracy", "precision", "recall", "f1"]})
    print("\nClassification report on TEST (label 1=vulgar):")
    print(classification_report(yte, clf.predict(Xte), target_names=["non_vulgar(0)", "vulgar(1)"]))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save
    joblib.dump(
        {
            "pipeline": clf,
            "model_name": args.model_dir,
            "max_length": int(max_len),
            "auto_max_length": bool(args.auto_max_length),
            "auto_max_percentile": float(args.auto_max_percentile),
            "auto_max_cap": int(args.auto_max_cap),
            "label_map": {"non vulgar": 0, "vulgar": 1},
            "finetune_embeddings": bool(args.finetune_embeddings),
            "ft_epochs": int(args.ft_epochs),
            "ft_lr": float(args.ft_lr),
            "svm_c": float(args.svm_c),
        },
        out_dir / "svm.joblib",
    )

    metrics = {
        "val": m_val,
        "test": m_test,
        "train_size": int(len(splits["train"])),
        "val_size": int(len(splits["val"])),
        "test_size": int(len(splits["test"])),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSaved SVM pipeline to:", (out_dir / "svm.joblib").resolve())
    print("Saved metrics to:", (out_dir / "metrics.json").resolve())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
