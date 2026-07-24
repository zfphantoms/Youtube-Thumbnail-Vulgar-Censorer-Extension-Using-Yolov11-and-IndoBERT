"""Hyperparameter Tuning IndoBERT - Skenario Lanjutan Khusus Batch Size 32

Skrip ini akan menguji Batch Size 32 dan SECARA OTOMATIS membandingkan
hasilnya dengan file riwayat tuning sebelumnya (jika ada).
"""

import argparse
import os
import random
import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
from sklearn.model_selection import train_test_split
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments
)
from transformers.trainer_utils import get_last_checkpoint

MODEL_NAME = "indobenchmark/indobert-large-p2"
LABEL_MAP = {"vulgar": 1, "non vulgar": 0, "nonvulgar": 0, "non-vulgar": 0, "non_vulgar": 0}

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def preprocess_text(text: str) -> str:
    if text is None: return ""
    t = str(text).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"[^0-9a-zA-Z_\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t, flags=re.UNICODE).strip()

def load_data(csv_path: Path):
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8", engine="python")
    df["teks"] = df["teks"].astype(str).map(preprocess_text)
    df = df[df["teks"].str.len() > 0]
    df = df.drop_duplicates(subset=["teks"], keep="first").reset_index(drop=True)

    labels, valid_mask = [], []
    for raw in df["kelas"].tolist():
        k = re.sub(r"\s+", " ", str(raw).strip().lower())
        k = k.replace("nonvulgar", "non vulgar").replace("non-vulgar", "non vulgar").replace("non_vulgar", "non vulgar")
        if k in LABEL_MAP:
            labels.append(LABEL_MAP[k])
            valid_mask.append(True)
        else:
            labels.append(-1)
            valid_mask.append(False)
            
    df["labels"] = labels
    return df[np.array(valid_mask)].reset_index(drop=True)

def compute_metrics(eval_pred):
    preds = np.argmax(eval_pred.predictions, axis=-1)
    acc = accuracy_score(eval_pred.label_ids, preds)
    p, r, f1, _ = precision_recall_fscore_support(eval_pred.label_ids, preds, average="binary", pos_label=1)
    mcc = matthews_corrcoef(eval_pred.label_ids, preds)
    return {"accuracy": float(acc), "precision": float(p), "recall": float(r), "f1": float(f1), "mcc": float(mcc)}

def load_previous_results(out_dir: Path) -> list:
    """Mencari file JSON dari tuning sebelumnya untuk digabungkan."""
    old_json = out_dir / "tuning_results_final.json"
    if old_json.exists():
        try:
            with open(old_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                print(f"📥 Ditemukan {len(data)} data riwayat eksperimen sebelumnya. Siap digabungkan!")
                return data
        except Exception as e:
            print(f"⚠️ Gagal membaca riwayat lama: {e}")
    return []

def main():
    parser = argparse.ArgumentParser(description="Tuning Khusus Batch 32")
    parser.add_argument("--csv", type=str, default="data_text.csv")
    parser.add_argument("--output", type=str, default="runs/hyperparameter_tuning_indobert")
    parser.add_argument("--batch", type=int, default=32, help="Effective Batch Size")
    parser.add_argument("--physical_batch", type=int, default=2, help="Batas maksimal VRAM")
    parser.add_argument("--lrs", type=str, default="1e-5,2e-5,5e-5", help="Daftar Learning Rate")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--max_length", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lrs = [float(x.strip()) for x in args.lrs.split(",")]
    grad_accum = args.batch // args.physical_batch

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # LOAD RIWAYAT LAMA
    previous_results = load_previous_results(out_dir)

    print("\n" + "="*80)
    print("🚀 HYPERPARAMETER TUNING — SKENARIO KHUSUS BATCH 32")
    print("="*80)
    print(f"  Effective Batch Size : {args.batch}")
    print(f"  Physical Batch       : {args.physical_batch} (VRAM Safe)")
    print(f"  Grad Accumulation    : {grad_accum}")
    print(f"  Learning Rates       : {lrs}")
    print(f"  Total Skenario Lama  : {len(previous_results)}")
    print("="*80)

    df = load_data(Path(args.csv))
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=args.seed, stratify=df["labels"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=args.seed, stratify=temp_df["labels"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    def tokenize_fn(batch):
        return tokenizer(batch["teks"], truncation=True, padding="max_length", max_length=args.max_length)

    ds_train = Dataset.from_pandas(train_df).map(tokenize_fn, batched=True, remove_columns=["teks"])
    ds_val = Dataset.from_pandas(val_df).map(tokenize_fn, batched=True, remove_columns=["teks"])
    ds_test = Dataset.from_pandas(test_df).map(tokenize_fn, batched=True, remove_columns=["teks"])

    new_results = []

    for lr in lrs:
        print(f"\n🔄 MULAI EKSPERIMEN -> Batch: {args.batch} | LR: {lr}")
        set_seed(args.seed)
        start_time = time.time()

        run_name = f"bs{args.batch}_lr{lr}"
        run_out = out_dir / run_name

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2, use_safetensors=True,
            id2label={0: "non vulgar", 1: "vulgar"}, label2id={"non vulgar": 0, "vulgar": 1}
        )

        training_args = TrainingArguments(
            output_dir=str(run_out),
            learning_rate=lr,
            per_device_train_batch_size=args.physical_batch,
            per_device_eval_batch_size=args.physical_batch,
            gradient_accumulation_steps=grad_accum,
            num_train_epochs=args.epochs,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            seed=args.seed,
            report_to="none"
        )

        trainer = Trainer(
            model=model, args=training_args,
            train_dataset=ds_train, eval_dataset=ds_val,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        )

        # Cek apakah ada checkpoint lama di dalam folder skenario ini
        last_checkpoint = None
        if os.path.isdir(str(run_out)):
            last_checkpoint = get_last_checkpoint(str(run_out))
            
        if last_checkpoint is not None:
            print(f"🔥 Mendeteksi checkpoint lama! Melanjutkan training dari: {last_checkpoint}")
            trainer.train(resume_from_checkpoint=last_checkpoint)
        else:
            trainer.train()
        
        print(f"🧪 Menguji performa model Batch {args.batch} - LR {lr} pada Data Test...")
        preds = trainer.predict(ds_test)
        metrics = compute_metrics(preds)
        
        train_time = (time.time() - start_time) / 60.0

        res_dict = {
            "Batch_Size": args.batch,
            "Learning_Rate": lr,
            "Accuracy": round(metrics["accuracy"], 4),
            "F1_Score": round(metrics["f1"], 4),
            "Precision": round(metrics["precision"], 4),
            "Recall": round(metrics["recall"], 4),
            "MCC": round(metrics["mcc"], 4),
            "Time_Minutes": round(train_time, 1),
            "Status": "SUCCESS"
        }
        new_results.append(res_dict)

        (run_out / "test_metrics.json").write_text(json.dumps(res_dict, indent=2))
        
        del model, trainer
        torch.cuda.empty_cache()

    # GABUNGKAN HASIL BARU DENGAN RIWAYAT LAMA
    all_results = previous_results + new_results

    df_results = pd.DataFrame(all_results)
    
    if 'Time(min)' in df_results.columns and 'Time_Minutes' in df_results.columns:
        df_results['Time_Minutes'] = df_results['Time_Minutes'].fillna(df_results['Time(min)'])
    
    df_results = df_results.sort_values(by=["F1_Score", "Accuracy"], ascending=[False, False]).reset_index(drop=True)
    df_results.index += 1 
    
    print("\n" + "="*90)
    print("🏆 KLASEMEN AKHIR: GABUNGAN BATCH 8, 16, dan 32 🏆")
    print("="*90)
    print(df_results[["Batch_Size", "Learning_Rate", "Accuracy", "F1_Score", "Precision", "Recall", "MCC", "Time_Minutes"]].to_string())
    print("="*90)

    csv_path = out_dir / "tuning_results_combined_table.csv"
    df_results.to_csv(csv_path, index_label="Rank")
    (out_dir / "tuning_results_final_combined.json").write_text(json.dumps(all_results, indent=2))
    print(f"✅ Tabel gabungan berhasil disimpan ke: {csv_path}")

    # Plot Bar Chart Gabungan
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_results, x="Batch_Size", y="F1_Score", hue="Learning_Rate", palette="Set2")
    plt.title("Perbandingan F1-Score: Batch 8 vs 16 vs 32", fontweight="bold", pad=15)
    plt.xlabel("Effective Batch Size", fontweight="bold")
    plt.ylabel("F1-Score", fontweight="bold")
    plt.ylim(0.95, 1.0) 
    plt.legend(title='Learning Rate')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
        
    plt.tight_layout()
    plt.savefig(out_dir / "barchart_combined_all.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()