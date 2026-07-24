import os
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a SINGLE YOLO11 variant safely")

    p.add_argument("--variant", type=str, required=True, choices=["nano", "small", "medium"])
    p.add_argument("--data", default="dataset_yolo")
    p.add_argument("--project", default="runs_cls_experiment")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr0", type=float, default=0.0001)
    p.add_argument("--optimizer", default="AdamW")
    
    # TAMBAHAN: Membuka kunci agar Anda bisa memaksa masuk batch size dari terminal
    p.add_argument("--batch", type=int, default=None, help="Paksa nilai batch size secara manual")
    
    return p

def main():
    args = _build_argparser().parse_args()

    configs = {
        "nano": {"weights": "yolo11n-cls.pt", "default_batch": 16},
        "small": {"weights": "yolo11s-cls.pt", "default_batch": 4},
        "medium": {"weights": "yolo11m-cls.pt", "default_batch": 2}
    }

    selected = args.variant.lower()
    model_weights = configs[selected]["weights"]
    
    # LOGIKA BARU: Jika Anda memasukkan --batch di terminal, gunakan angka itu. Jika tidak, pakai nilai aman.
    final_batch = args.batch if args.batch is not None else configs[selected]["default_batch"]
    run_name = f"yolo11{selected}_compare"

    print(f"\n{'='*60}")
    print(f"🚀 MEMULAI TRAINING TUNGGAL: YOLOv11 {selected.upper()}")
    print(f"📦 Weights: {model_weights} | ⚠️ Batch Size (Dipaksa): {final_batch} | ⚙️ Workers: {args.workers}")
    print(f"{'='*60}\n")

    model = YOLO(model_weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=final_batch,
        workers=args.workers,
        project=args.project,
        name=run_name,
        patience=args.patience,
        lr0=args.lr0,
        optimizer=args.optimizer,
        amp=False 
    )

    print(f"\n--- Evaluasi {selected.upper()} pada Test Split ---")
    model.val(data=args.data, split="test")
    print(f"\n✅ Eksekusi YOLOv11 {selected.upper()} Selesai Penuh!")

if __name__ == "__main__":
    main()