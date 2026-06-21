from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.config import CLASS_NAMES, DATA_ROOT, IMAGE_SIZE, OUTPUT_DIR, RANDOM_SEED
from src.data import LungColonDataset, collect_samples, stratified_split
from src.metrics import save_classification_outputs, save_summary, save_training_curves
from src.models import build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lung-colon image classifiers.")
    parser.add_argument("--model", choices=["cnn", "vit", "hybrid"], default="cnn")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=None)
    return parser.parse_args()


def make_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False, disable=True):
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in tqdm(loader, leave=False, disable=True):
        logits = model(images.to(device))
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return y_true, y_pred


def main() -> None:
    args = parse_args()
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = collect_samples(args.data_root, max_per_class=args.max_per_class)
    train_samples, val_samples, test_samples = stratified_split(samples)
    train_transform, eval_transform = make_transforms()

    train_loader = DataLoader(
        LungColonDataset(train_samples, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        LungColonDataset(val_samples, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        LungColonDataset(test_samples, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    run_name = f"{args.model}_{int(time.time())}"
    best_val_acc = 0.0
    best_path = args.output_dir / f"best_{run_name}.pt"
    history: list[dict] = []
    start_time = time.time()

    print(f"Device: {device}")
    print(f"Model: {args.model} | Parameters: {count_parameters(model):,}")
    print(f"Samples: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            args.output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    y_true, y_pred = predict(model, test_loader, device)

    save_training_curves(history, args.output_dir, run_name)
    report = save_classification_outputs(y_true, y_pred, CLASS_NAMES, args.output_dir, run_name)
    elapsed = time.time() - start_time
    save_summary(
        {
            "model": args.model,
            "run_name": run_name,
            "device": str(device),
            "parameters": count_parameters(model),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "test_samples": len(test_samples),
            "best_val_accuracy": best_val_acc,
            "test_accuracy": report["accuracy"],
            "training_seconds": elapsed,
            "best_model_path": str(best_path),
        },
        args.output_dir,
        run_name,
    )
    print(f"Done. Test accuracy: {report['accuracy']:.4f}. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
