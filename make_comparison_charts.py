from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def autolabel(ax, bars, fmt="{:.4f}", y_offset=0.01):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    df = pd.DataFrame(
        [
            {
                "model": "CNN",
                "val_accuracy": 0.9856,
                "test_accuracy": 0.9861,
                "f1_score": 0.9861,
                "parameters_m": 1.174501,
                "training_min": 2357.27 / 60,
            },
            {
                "model": "ViT",
                "val_accuracy": 0.9627,
                "test_accuracy": 0.9621,
                "f1_score": 0.9620,
                "parameters_m": 1.375109,
                "training_min": 1259.15 / 60,
            },
            {
                "model": "Hybrid",
                "val_accuracy": 0.9896,
                "test_accuracy": 0.9909,
                "f1_score": 0.9909,
                "parameters_m": 2.152997,
                "training_min": 1799.89 / 60,
            },
        ]
    )

    colors = ["#4C78A8", "#F58518", "#54A24B"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(df))
    width = 0.25
    bars1 = ax.bar([i - width for i in x], df["val_accuracy"], width, label="Validation Acc.", color="#8FB9E5")
    bars2 = ax.bar(x, df["test_accuracy"], width, label="Test Acc.", color="#4C78A8")
    bars3 = ax.bar([i + width for i in x], df["f1_score"], width, label="F1-score", color="#1F4E79")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model"])
    ax.set_ylim(0.94, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    autolabel(ax, bars2, "{:.4f}", 0.001)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_performance.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bars = ax.bar(df["model"], df["parameters_m"], color=colors)
    ax.set_ylabel("Parameters (Million)")
    ax.set_title("Model Complexity")
    ax.grid(axis="y", alpha=0.25)
    autolabel(ax, bars, "{:.2f}M", 0.03)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_parameters.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bars = ax.bar(df["model"], df["training_min"], color=colors)
    ax.set_ylabel("Training Time (min)")
    ax.set_title("Training Time Comparison")
    ax.grid(axis="y", alpha=0.25)
    autolabel(ax, bars, "{:.1f}", 0.6)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_training_time.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
