from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def add_box(ax, xy, width, height, text, facecolor, edgecolor="#333333"):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#1f1f1f",
    )


def add_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.4,
        color="#333333",
    )
    ax.add_patch(arrow)


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        ((0.2, 1.05), 1.25, 0.9, "Input\n224x224 RGB", "#d9edf8"),
        ((1.9, 1.05), 1.45, 0.9, "CNN Blocks\nLocal Features", "#dff0d8"),
        ((3.8, 1.05), 1.45, 0.9, "Feature Map\n14x14x256", "#f7ecb5"),
        ((5.7, 1.05), 1.35, 0.9, "Projection\nTokens", "#f5d6c6"),
        ((7.45, 1.05), 1.45, 0.9, "Transformer\nEncoder", "#e3d7f4"),
        ((9.35, 1.05), 1.35, 0.9, "Classifier\n5 Classes", "#f2dede"),
    ]

    for xy, width, height, text, color in boxes:
        add_box(ax, xy, width, height, text, color)

    arrows = [
        ((1.45, 1.5), (1.9, 1.5)),
        ((3.35, 1.5), (3.8, 1.5)),
        ((5.25, 1.5), (5.7, 1.5)),
        ((7.05, 1.5), (7.45, 1.5)),
        ((8.9, 1.5), (9.35, 1.5)),
    ]
    for start, end in arrows:
        add_arrow(ax, start, end)

    ax.text(
        5.5,
        2.55,
        "Hybrid CNN-Transformer Architecture",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        5.5,
        0.35,
        "CNN extracts local histopathological texture patterns; Transformer models global relations between extracted feature tokens.",
        ha="center",
        va="center",
        fontsize=9,
        color="#333333",
    )

    fig.tight_layout()
    fig.savefig(output_dir / "hybrid_cnn_transformer_diagram.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "hybrid_cnn_transformer_diagram.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
