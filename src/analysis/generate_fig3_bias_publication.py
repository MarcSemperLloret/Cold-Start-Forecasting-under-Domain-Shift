"""Generate a clean publication-quality bias decomposition figure.

The original Figure 3 was too dense and some annotations overlapped. This
version uses four panels with controlled annotation placement and exports both
PDF (vector) and PNG (high resolution).

Usage:
    python src/analysis/generate_fig3_bias_publication.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGS_DIR = PROJECT_DIR / "results" / "figures"


matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BLUE = "#2166ac"
RED = "#b2182b"
ORANGE = "#ef8a62"
GRAY = "#4d4d4d"
LIGHT_GRAY = "#f2f2f2"


def load_data() -> tuple[pd.DataFrame, dict[str, float]]:
    bias = pd.read_csv(TABLES_DIR / "bias_per_building.csv")
    summary_df = pd.read_csv(TABLES_DIR / "bias_decomposition_summary.csv")
    summary = dict(zip(summary_df["analysis"], summary_df["value"]))
    # The diagnostic numbers in the manuscript are reported for seed 42.
    bias = bias[bias["seed"] == 42].copy()
    return bias, summary


def annotate_box(ax: plt.Axes, text: str, loc: str = "upper right") -> None:
    xy = {
        "upper right": (0.97, 0.97, "right", "top"),
        "upper left": (0.03, 0.97, "left", "top"),
        "lower right": (0.97, 0.05, "right", "bottom"),
        "lower left": (0.03, 0.05, "left", "bottom"),
    }[loc]
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        ha=xy[2],
        va=xy[3],
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c7c7c7", lw=0.7),
    )


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    df, summary = load_data()

    oracle_bias = df["oracle_bias"].to_numpy()
    oracle_abs = df["oracle_bias_abs"].to_numpy()
    raw_mae = df["raw_mae"].to_numpy()
    corrected_mae = df["corrected_mae"].to_numpy()
    bias_fraction = np.clip(df["bias_fraction"].to_numpy(), 0, 1.2)

    frac = float(summary["oracle_bias_fraction"])
    r2 = float(summary["metadata_regression_r2"])
    within = float(summary["within_site_variance_pct"])
    high_bias = 100 * np.mean(oracle_abs > 0.005)
    mean_raw = float(np.mean(raw_mae))
    mean_corrected = float(np.mean(corrected_mae))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)

    # A. Signed oracle bias distribution
    ax = axes[0, 0]
    bins = np.linspace(np.percentile(oracle_bias, 1), np.percentile(oracle_bias, 99), 34)
    ax.hist(oracle_bias, bins=bins, color=BLUE, alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=GRAY, lw=1.0, ls="--")
    ax.axvline(np.mean(oracle_bias), color=RED, lw=1.2)
    ax.set_title("(a) Signed building offset")
    ax.set_xlabel(r"Oracle bias, $\bar{\epsilon}_b$")
    ax.set_ylabel("Buildings")
    annotate_box(
        ax,
        f"Mean |bias| = {np.mean(oracle_abs):.4f}\n"
        f"|bias| > 0.005: {high_bias:.0f}%",
        loc="upper right",
    )

    # B. Raw vs oracle-corrected MAE
    ax = axes[0, 1]
    lim = max(np.percentile(raw_mae, 98), np.percentile(corrected_mae, 98)) * 1.1
    ax.scatter(raw_mae, corrected_mae, s=14, color=ORANGE, alpha=0.55, edgecolor="none")
    ax.plot([0, lim], [0, lim], color=GRAY, lw=0.9, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title("(b) Oracle offset correction")
    ax.set_xlabel("Cold-start MAE")
    ax.set_ylabel("MAE after oracle bias correction")
    annotate_box(
        ax,
        f"Mean MAE: {mean_raw:.4f}\n"
        f"Corrected: {mean_corrected:.4f}",
        loc="upper left",
    )

    # C. Bias fraction distribution
    ax = axes[1, 0]
    ax.hist(bias_fraction, bins=np.linspace(0, 1.2, 32), color=RED, alpha=0.78, edgecolor="white", linewidth=0.4)
    ax.axvline(frac, color=BLUE, lw=1.3)
    ax.set_title("(c) Offset-attributable error")
    ax.set_xlabel("Fraction of MAE explained by offset")
    ax.set_ylabel("Buildings")
    annotate_box(ax, f"Mean fraction = {frac:.1%}", loc="upper right")

    # D. Mechanism summary panel
    ax = axes[1, 1]
    ax.set_axis_off()
    ax.set_title("(d) Diagnostic summary", loc="left", pad=8)
    rows = [
        ("Offset-correctable MAE", f"{frac:.1%}"),
        ("Metadata -> bias CV R2", f"{r2:.2f}"),
        ("Within-site bias variance", f"{within:.1f}%"),
        ("Interpretation", "local mismatch"),
    ]
    y = 0.82
    for label, value in rows:
        ax.add_patch(
            plt.Rectangle(
                (0.03, y - 0.075),
                0.94,
                0.12,
                transform=ax.transAxes,
                facecolor=LIGHT_GRAY,
                edgecolor="white",
                lw=0.8,
            )
        )
        ax.text(0.07, y, label, transform=ax.transAxes, ha="left", va="center", color=GRAY)
        ax.text(0.93, y, value, transform=ax.transAxes, ha="right", va="center", fontweight="bold")
        y -= 0.17
    ax.text(
        0.05,
        0.08,
        "Static metadata and metadata graphs do not\n"
        "recover this building-specific component;\n"
        "short local calibration measures it directly.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.7,
        color=GRAY,
    )

    for ext in ["pdf", "png"]:
        out = FIGS_DIR / f"fig3_bias_decomposition.{ext}"
        fig.savefig(out)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()

