from ultralytics import YOLO
import torch
from pathlib import Path
import argparse


def _count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if not folder.exists():
        return 0
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _print_dataset_summary(dataset_root: Path, class_names: list[str]) -> None:
    print("\nDataset summary:")
    for split in ["train", "val", "test"]:
        split_total = 0
        parts = []
        for cls in class_names:
            n = _count_images(dataset_root / split / cls)
            split_total += n
            parts.append(f"{cls}={n}")
        print(f"  {split}: {split_total} ({', '.join(parts)})")


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train YOLO11 classifier on dataset_yolo")

    # Data/model
    p.add_argument("--data", default="dataset_yolo", help="Dataset root folder containing train/val/test")
    p.add_argument(
        "--model",
        default="yolo11n-cls.yaml",
        help="Model config/weights. Use *.yaml for from-scratch, *.pt for pretrained transfer learning.",
    )

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="0,1,2... or 'cpu'. Default: auto")
    p.add_argument("--seed", type=int, default=0)

    # Checkpoint saving
    p.add_argument(
        "--save_period",
        type=int,
        default=5,
        help="Save a checkpoint every N epochs. Set -1 to disable periodic saving.",
    )

    # Early stopping (Ultralytics)
    p.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs with no improvement. Set 0 to disable.",
    )

    # Optim
    p.add_argument("--optimizer", default="auto", help="auto, SGD, AdamW, ...")
    p.add_argument("--lr0", type=float, default=0.01, help="Initial LR (ignored if optimizer=auto)")
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--weight_decay", type=float, default=0.0005)

    # Regularization/augment
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--erasing", type=float, default=0.4)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--cutmix", type=float, default=0.0)

    # Run output
    p.add_argument("--project", default="runs_cls")
    p.add_argument("--name", default="yolo11_vulgar_nonvulgar_scratch")

    # Behavior
    p.add_argument(
        "--pretrained",
        action="store_true",
        help="Enable pretrained weights (useful with *.pt, or some yaml configs). Default is False for from-scratch.",
    )
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint in the run folder")

    # Validation control
    p.add_argument(
        "--skip_test",
        action="store_true",
        help="Skip evaluating on test split (useful if the dataset has no test/ folder).",
    )

    return p


def main():
    args = _build_argparser().parse_args()

    print("torch:", torch.__version__)

    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device != "cpu" and torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))

    # Update these if you change class folder names
    class_names = ["vulgar", "nonvulgar"]

    dataset_root = Path(args.data)
    _print_dataset_summary(dataset_root, class_names)

    if str(args.model).lower().endswith(".yaml") and not args.pretrained:
        print("\n[INFO] Training FROM SCRATCH (random init, no pretrained weights).")
    else:
        print("\n[INFO] Training with pretrained/transfer setting (pretrained=%s)." % args.pretrained)

    model = YOLO(args.model)

    model.train(
        data=str(dataset_root),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        pretrained=bool(args.pretrained),
        resume=bool(args.resume),
        seed=args.seed,
        patience=args.patience,
        save_period=args.save_period,
        optimizer=args.optimizer,
        lr0=args.lr0,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        erasing=args.erasing,
        mixup=args.mixup,
        cutmix=args.cutmix,
    )

    model.val(data=str(dataset_root), device=device)

    if not args.skip_test:
        model.val(data=str(dataset_root), split="test", device=device)


if __name__ == "__main__":
    main()
