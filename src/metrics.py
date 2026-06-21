from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix


def save_classification_outputs(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_dir: Path,
    run_name: str,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / f"metrics_{run_name}.csv")

    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=30,
        colorbar=False,
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{run_name}.png", dpi=180)
    plt.close(fig)
    return report


def save_training_curves(history: list[dict], output_dir: Path, run_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    df.to_csv(output_dir / f"history_{run_name}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_acc"], label="train")
    axes[1].plot(df["epoch"], df["val_acc"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"curves_{run_name}.png", dpi=180)
    plt.close(fig)


def save_summary(summary: dict, output_dir: Path, run_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"summary_{run_name}.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


def accuracy_from_logits(logits, labels) -> float:
    predictions = np.asarray(logits).argmax(axis=1)
    labels = np.asarray(labels)
    return float((predictions == labels).mean())
