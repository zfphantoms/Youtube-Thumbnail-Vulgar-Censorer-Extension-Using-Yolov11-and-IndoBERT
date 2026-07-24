import json
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare YOLO11 nano, small, and medium models")

    # Data/model (Disetel default untuk Kaggle agar kamu tidak perlu mengetik panjang di CLI)
    p.add_argument("--data", default="/kaggle/input/nama-dataset-kamu/dataset_yolo", help="Dataset root folder")
    p.add_argument("--project", default="/kaggle/working/runs_cls_experiment", help="Project folder to save results")
    
    # Training hyperparameters utama
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2) # Di Kaggle, disarankan max 2 agar tidak membebani CPU
    p.add_argument("--device", default=None, help="0,1,2... or 'cpu'. Default: auto")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    p.add_argument("--optimizer", default="auto", help="Optimizer (e.g. auto, SGD, AdamW)")
    p.add_argument("--weight_decay", type=float, default=0.0005)
    
    # TAMBAHAN: Hyperparameter spesifik untuk Klasifikasi & Augmentasi Gambar
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout rate untuk mencegah overfitting")
    p.add_argument("--label_smoothing", type=float, default=0.1, help="Mencegah model terlalu 'overconfident'")
    p.add_argument("--erasing", type=float, default=0.4, help="Random erasing augmentasi")
    
    return p

def main():
    args = _build_argparser().parse_args()

    print("torch:", torch.__version__)
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device != "cpu" and torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))

    dataset_root = Path(args.data)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_root}. Pastikan path Kaggle sudah benar.")

    # =====================================================================
    # PENGATURAN HYPERPARAMETER MASING-MASING VARIAN
    # =====================================================================
    # Model lebih besar diberi dropout lebih tinggi untuk mencegah overfitting
    models_to_test = {
        "Nano": {
            "weights": "yolo11n-cls.pt",
            "custom_hparams": {
                "dropout": 0.0,         # Nano jarang overfit, tidak perlu dropout
                "lr0": args.lr0
            }
        },
        "Small": {
            "weights": "yolo11s-cls.pt",
            "custom_hparams": {
                "dropout": 0.1,         # Small butuh sedikit dropout
                "lr0": args.lr0
            }
        },
        "Medium": {
            "weights": "yolo11m-cls.pt",
            "custom_hparams": {
                "dropout": 0.2,         # Medium sangat rentan overfit, dropout dinaikkan
                "lr0": args.lr0 * 0.5   # Learning rate diturunkan 50% agar gradien stabil
            }
        }
    }

    results_summary = {}

    for size_name, config in models_to_test.items():
        model_weights = config["weights"]
        custom_hp = config["custom_hparams"]
        
        print(f"\n" + "="*60)
        print(f"=== Eksekusi YOLOv11 {size_name} ({model_weights}) ===")
        print(f"=== Dropout: {custom_hp['dropout']} | LR: {custom_hp['lr0']} ===")
        print("="*60 + "\n")

        run_name = f"yolo11{size_name.lower()}_compare"
        
        # Load model
        model = YOLO(model_weights)

        # Train model dengan penggabungan hyperparameter
        train_results = model.train(
            data=str(dataset_root),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            project=args.project,
            name=run_name,
            pretrained=True,
            patience=args.patience,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            erasing=args.erasing,
            # Timpa parameter default dengan parameter khusus masing-masing varian
            dropout=custom_hp.get("dropout", args.dropout),
            lr0=custom_hp.get("lr0", args.lr0)
        )

        # Validate on test split
        print(f"\n--- Evaluasi {size_name} pada Split Test ---")
        try:
            val_results = model.val(data=str(dataset_root), split="test", device=device)
            top1_acc = getattr(val_results, 'top1', None)
            top5_acc = getattr(val_results, 'top5', None)
            
            if top1_acc is None:
                if hasattr(val_results, 'results_dict'):
                    top1_acc = val_results.results_dict.get('metrics/accuracy_top1', 0.0)
                    top5_acc = val_results.results_dict.get('metrics/accuracy_top5', 0.0)
                else:
                    top1_acc = 0.0; top5_acc = 0.0
        except Exception as e:
            print(f"Error saat validasi {size_name}: {e}")
            top1_acc = 0.0; top5_acc = 0.0

        # Save result metrics
        save_dir = getattr(model.trainer, "save_dir", str(Path(args.project) / run_name))
        best_pt = Path(save_dir) / "weights" / "best.pt"

        results_summary[size_name] = {
            "model_weights": model_weights,
            "top1_accuracy": float(top1_acc),
            "top5_accuracy": float(top5_acc),
            "best_weights": str(best_pt),
            "applied_dropout": custom_hp.get("dropout"),
            "applied_lr0": custom_hp.get("lr0")
        }

    # Save summary to JSON
    out_dir = Path(args.project)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "experiment_summary.json"
    
    with open(out_path, "w") as f:
        json.dump(results_summary, f, indent=4)

    # Print Comparison Table
    print("\n" + "="*70)
    print("=== RINGKASAN PERBANDINGAN EKSPERIMEN ===")
    print("="*70)
    print(f"{'Varian':<10} | {'Top-1 Acc':<12} | {'Top-5 Acc':<12} | {'Dropout':<8} | {'LR0':<8}")
    print("-" * 70)
    for size_name, metrics in results_summary.items():
        top1 = f"{metrics['top1_accuracy']:.4f}"
        top5 = f"{metrics['top5_accuracy']:.4f}"
        drop = f"{metrics['applied_dropout']}"
        lr = f"{metrics['applied_lr0']:.4f}"
        print(f"{size_name:<10} | {top1:<12} | {top5:<12} | {drop:<8} | {lr:<8}")
    print("="*70 + "\n")
    print(f"Detail lengkap disimpan ke: {out_path}")

if __name__ == "__main__":
    main()