"""Generate a clean conceptual pipeline figure for the manuscript.

The figure is intentionally sparse. Long explanations are kept in the caption
and manuscript text; the figure itself uses short labels to avoid crowding.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_DIR = Path(__file__).resolve().parents[2]
FIGS_DIR = PROJECT_DIR / "results" / "figures"

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

BLUE = "#2166ac"
LIGHT_BLUE = "#dceaf7"
ORANGE = "#d6604d"
LIGHT_ORANGE = "#f6ddd8"
GREEN = "#1b7837"
LIGHT_GREEN = "#dcf0d6"
YELLOW = "#fff4bf"
YELLOW_EDGE = "#a87900"
GRAY = "#4d4d4d"
LIGHT_GRAY = "#f4f4f4"
EDGE = "#3a3a3a"


def add_box(ax, x, y, w, h, title, subtitle=None, fc=LIGHT_GRAY, ec=EDGE):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.9,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.60, title, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.32, subtitle, ha="center", va="center", fontsize=7.4, color=GRAY)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9, fontweight="bold")
    return patch


def add_arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.2, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.6, 2.75))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Regime headers
    ax.text(0.08, 0.93, "Day-zero inputs", fontsize=9.5, fontweight="bold", color=GRAY)
    ax.text(0.39, 0.93, "Candidate priors", fontsize=9.5, fontweight="bold", color=GRAY)
    ax.text(0.78, 0.93, "Local calibration", fontsize=9.5, fontweight="bold", color=GRAY)

    # Boxes, deliberately short labels
    add_box(ax, 0.05, 0.62, 0.19, 0.15, "Metadata", None, LIGHT_BLUE, BLUE)
    ax.text(0.145, 0.58, "static attributes", ha="center", va="top", fontsize=7.1, color=GRAY)
    add_box(ax, 0.05, 0.31, 0.19, 0.15, "Exogenous", None, LIGHT_BLUE, BLUE)
    ax.text(0.145, 0.27, "calendar + weather", ha="center", va="top", fontsize=7.1, color=GRAY)

    add_box(ax, 0.34, 0.64, 0.18, 0.13, "MLP", None, LIGHT_GRAY, GRAY)
    ax.text(0.43, 0.60, "metadata-only", ha="center", va="top", fontsize=7.0, color=GRAY)
    add_box(ax, 0.34, 0.30, 0.18, 0.13, "GraphSAGE", None, LIGHT_ORANGE, ORANGE)
    ax.text(0.43, 0.26, "metadata graph", ha="center", va="top", fontsize=7.0, color=GRAY)

    add_box(ax, 0.60, 0.46, 0.15, 0.14, "Day-zero", None, YELLOW, YELLOW_EDGE)
    ax.text(0.675, 0.42, "forecast", ha="center", va="top", fontsize=7.1, color=GRAY)

    add_box(ax, 0.82, 0.62, 0.14, 0.15, "1--30 days", None, LIGHT_GREEN, GREEN)
    ax.text(0.89, 0.58, "local data", ha="center", va="top", fontsize=7.1, color=GRAY)
    add_box(ax, 0.82, 0.31, 0.14, 0.15, "Bias", None, LIGHT_GREEN, GREEN)
    ax.text(0.89, 0.27, "calibration", ha="center", va="top", fontsize=7.1, color=GRAY)

    # Arrows
    add_arrow(ax, 0.24, 0.695, 0.34, 0.705, BLUE)
    add_arrow(ax, 0.24, 0.385, 0.34, 0.365, BLUE)
    add_arrow(ax, 0.52, 0.705, 0.60, 0.55, GRAY)
    add_arrow(ax, 0.52, 0.365, 0.60, 0.50, ORANGE)
    add_arrow(ax, 0.75, 0.53, 0.82, 0.695, GREEN, rad=0.06)
    add_arrow(ax, 0.89, 0.62, 0.89, 0.46, GREEN)

    # Minimal result callouts
    ax.text(0.43, 0.13, "graph vs no graph", ha="center", va="center", fontsize=7.2, color=GRAY)
    ax.text(0.89, 0.13, "estimate offset", ha="center", va="center", fontsize=7.2, color=GRAY)

    # Thin separators
    ax.plot([0.285, 0.285], [0.20, 0.86], color="#dddddd", lw=0.8)
    ax.plot([0.785, 0.785], [0.20, 0.86], color="#dddddd", lw=0.8)

    for ext in ["pdf", "png"]:
        out = FIGS_DIR / f"fig0_pipeline.{ext}"
        fig.savefig(out, dpi=450)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
