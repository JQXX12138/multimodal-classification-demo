"""Generate a pipeline diagram (docs/pipeline.png) using matplotlib."""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from configs.config import ROOT_DIR


def main():
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    box_style = dict(boxstyle="round,pad=0.3", edgecolor="#333333",
                     facecolor="#E8F0FE", linewidth=1.5)
    arrow_style = dict(arrowstyle="->", color="#555555", lw=1.8)

    positions = {
        "synthetic_img": (1.2, 3.6),
        "synthetic_tab": (1.2, 1.2),
        "resnet": (3.8, 3.6),
        "emb": (5.8, 3.6),
        "tabular_mlp": (3.8, 1.2),
        "fusion": (8.2, 2.4),
        "pred": (10.5, 2.4),
    }

    # Boxes
    boxes = [
        ("Synthetic\nImage", positions["synthetic_img"]),
        ("Synthetic\nTabular Data", positions["synthetic_tab"]),
        ("ResNet18\nBackbone", positions["resnet"]),
        ("512-dim\nEmbedding", positions["emb"]),
        ("MLP\nEncoder", positions["tabular_mlp"]),
        ("Late Fusion\nClassifier\n(MLP)", positions["fusion"]),
        ("Binary\nPrediction", positions["pred"]),
    ]
    for text, (x, y) in boxes:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=9, fontweight="bold", bbox=box_style)

    # Arrows
    arrows = [
        (1.9, 3.6, 3.2, 3.6),   # img -> resnet
        (4.45, 3.6, 5.2, 3.6),   # resnet -> emb
        (1.9, 1.2, 3.2, 1.2),    # tab -> mlp
        (6.1, 3.3, 7.8, 2.65),   # emb -> fusion
        (4.1, 1.5, 7.8, 2.15),   # mlp -> fusion
        (8.8, 2.4, 9.9, 2.4),    # fusion -> pred
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=arrow_style)

    # Section labels
    ax.text(3.5, 4.7, "Image Branch", ha="center", fontsize=10,
            fontweight="bold", color="#1A56DB")
    ax.text(3.5, 2.3, "Tabular Branch", ha="center", fontsize=10,
            fontweight="bold", color="#1A56DB")
    ax.text(8.2, 3.5, "Fusion", ha="center", fontsize=10,
            fontweight="bold", color="#C8382A")

    # Bounding boxes for branches
    rect_img = mpatches.FancyBboxPatch((0.8, 3.0), 5.5, 1.2,
        boxstyle="round,pad=0.1", edgecolor="#1A56DB", facecolor="none",
        linewidth=1, linestyle="--")
    rect_tab = mpatches.FancyBboxPatch((0.8, 0.6), 4.5, 1.2,
        boxstyle="round,pad=0.1", edgecolor="#1A56DB", facecolor="none",
        linewidth=1, linestyle="--")
    rect_fus = mpatches.FancyBboxPatch((7.5, 1.4), 3.5, 2.0,
        boxstyle="round,pad=0.1", edgecolor="#C8382A", facecolor="none",
        linewidth=1, linestyle="--")
    ax.add_patch(rect_img)
    ax.add_patch(rect_tab)
    ax.add_patch(rect_fus)

    # Title
    ax.set_title("Multimodal Classification Pipeline (Late Fusion)",
                 fontsize=13, fontweight="bold", pad=15)

    # Footer
    fig.text(0.5, -0.02,
             "Generic pipeline using synthetic data — for demonstration purposes only.",
             ha="center", fontsize=8, color="gray")

    os.makedirs(os.path.join(ROOT_DIR, "docs"), exist_ok=True)
    out_path = os.path.join(ROOT_DIR, "docs", "pipeline.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Pipeline diagram saved to {out_path}")


if __name__ == "__main__":
    main()
