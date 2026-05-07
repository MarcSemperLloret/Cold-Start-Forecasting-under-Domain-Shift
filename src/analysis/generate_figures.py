"""Generate publication-quality figures for the cold-start GNN paper.

Produces four figures from existing result CSVs:
  Figure 1 — Few-shot calibration curve (P1 and P2)
  Figure 2 — Behavioral homophily analysis (bar + scatter)
  Figure 3 — Bias decomposition (oracle bias + bias fraction)
  Figure 4 — Graph ablation in cold-start (macro MAE by model/graph)

Usage:
    python src/analysis/generate_figures.py
    python src/analysis/generate_figures.py --dpi 300 --fmt pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGS_DIR = PROJECT_DIR / "results" / "figures"

C_MLP = "#2166ac"
C_GNN = "#d6604d"
C_TRAIN = "#1a9641"
C_TESTTR = "#f4a11d"
C_TESTTS = "#d7191c"
C_WARM = "#666666"


# ── helpers ───────────────────────────────────────────────────────────────────

def _aggregate_curve(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["variant", "n_days"])["macro_mae"]
        .agg(mean="mean", std="std")
        .reset_index()
    )


def _ax_format_mae(ax: plt.Axes, ymax: float | None = None) -> None:
    ax.set_xlabel("Days of calibration data")
    ax.set_ylabel("Macro-MAE")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
    if ymax is not None:
        ax.set_ylim(top=ymax)
    ax.set_ylim(bottom=0)


# ── Figure 1: few-shot calibration curve ─────────────────────────────────────

def fig1_fewshot_curve(dpi: int, fmt: str) -> None:
    p1 = pd.read_csv(TABLES_DIR / "fewshot_curve_p1.csv")
    p2 = pd.read_csv(TABLES_DIR / "fewshot_curve_p2.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)

    WARM_START_P1 = 0.00288

    for ax, df, title in zip(axes, [p1, p2], ["(a) P1 — Leave-building-out", "(b) P2 — Leave-site-out"]):
        agg = _aggregate_curve(df)
        days = sorted(agg["n_days"].unique())
        x = list(range(len(days)))
        day_labels = [str(d) for d in days]

        for variant, color, ls, label in [
            ("mlp", C_MLP, "-", "MLP"),
            ("gnn", C_GNN, "--", "GNN"),
        ]:
            sub = agg[agg["variant"] == variant].set_index("n_days").loc[days]
            means = sub["mean"].values
            stds = sub["std"].fillna(0).values
            ax.plot(x, means, color=color, ls=ls, lw=1.8, marker="o", ms=4, label=label)
            ax.fill_between(x, means - stds, means + stds, color=color, alpha=0.15)

        if "P1" in title:
            ax.axhline(WARM_START_P1, color=C_WARM, ls=":", lw=1.2, label="Warm-start ref.")
            ax.annotate(
                "Warm-start\n(full history)",
                xy=(len(x) - 0.5, WARM_START_P1),
                xytext=(len(x) - 1.6, WARM_START_P1 + 0.0008),
                fontsize=7, color=C_WARM,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(day_labels)
        ax.set_title(title, pad=4)
        _ax_format_mae(ax)
        ax.legend(loc="upper right", frameon=False)

    fig.tight_layout(w_pad=2.0)
    out = FIGS_DIR / f"fig1_fewshot_curve.{fmt}"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 2: behavioral homophily ────────────────────────────────────────────

def fig2_homophily(dpi: int, fmt: str) -> None:
    edge_df = pd.read_csv(TABLES_DIR / "homophily_edge_type_comparison.csv")
    corr_df = pd.read_csv(TABLES_DIR / "homophily_improvement_correlation.csv")

    per_building_path = TABLES_DIR / "homophily_per_building.csv"
    transfer_path = TABLES_DIR / "diagnostic_transfer_by_building.csv"
    has_scatter = per_building_path.exists() and transfer_path.exists()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))

    # Panel A: bar chart — behavioral correlation by edge type
    ax = axes[0]
    keep = ["train-train", "test-train", "test-test"]
    colors = [C_TRAIN, C_TESTTR, C_TESTTS]
    labels = ["Train–Train", "Test–Train", "Test–Test"]
    sub = edge_df[edge_df["edge_type"].isin(keep)].set_index("edge_type").loc[keep]
    means = sub["mean"].values
    stds = sub["std"].values / np.sqrt(sub["n"].values)  # SE

    bars = ax.bar(labels, means, color=colors, width=0.5, yerr=stds,
                  error_kw=dict(ecolor="#333333", elinewidth=1.0, capsize=3))
    ax.set_ylim(0, 0.70)
    ax.set_ylabel("Mean Pearson correlation")
    ax.set_title("(a) Behavioral homophily by edge type", pad=4)

    # Annotate values on bars
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 0.015,
                f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Key stats
    tt = sub.loc["train-train", "mean"]
    tetr = sub.loc["test-train", "mean"]
    ax.annotate(
        f"Test–Train ≈ Train–Train\n({tetr:.3f} vs {tt:.3f})",
        xy=(0.98, 0.96), xycoords="axes fraction",
        ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8),
    )

    # Panel B: scatter or spearman stats
    ax = axes[1]
    if has_scatter:
        hom = pd.read_csv(per_building_path)
        tra = pd.read_csv(transfer_path)

        # Use only test-train buildings
        hom_test = hom[hom["edge_type"] == "test-train"][["building_id", "mean_behavioral_corr"]]

        # Average relative_improvement across seeds per building
        tra_mean = (
            tra.groupby("building_id")["relative_improvement"]
            .mean()
            .reset_index()
        )

        merged = hom_test.merge(tra_mean, on="building_id", how="inner")
        x = merged["mean_behavioral_corr"].values
        y = merged["relative_improvement"].values

        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]

        rho_row = corr_df[corr_df["feature"] == "mean_behavioral_corr"]
        rho = rho_row["spearman_rho"].values[0] if len(rho_row) else stats.spearmanr(x, y).correlation
        pv = rho_row["pvalue"].values[0] if len(rho_row) else stats.spearmanr(x, y).pvalue

        # Clip extreme outliers for display only (preserves Spearman annotation)
        y_clip = np.clip(y, -0.8, 0.8)
        n_clipped = int(np.sum(np.abs(y) > 0.8))

        ax.scatter(x, y_clip, s=10, alpha=0.45, color=C_GNN, linewidths=0)
        ax.axhline(0, color="#888888", lw=0.8, ls="--")

        # Regression line (on clipped data for visual consistency)
        m_fit, b_fit = np.polyfit(x, y_clip, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, m_fit * xs + b_fit, color="#333333", lw=1.0, ls="-")

        if n_clipped > 0:
            ax.annotate(f"{n_clipped} pts clipped to [−0.8, 0.8]",
                        xy=(0.02, 0.02), xycoords="axes fraction",
                        fontsize=6.5, color="#888888", ha="left", va="bottom")

        ax.set_xlabel("Mean behavioral corr. (test–train neighbors)")
        ax.set_ylabel("Relative improvement: GNN vs MLP")
        ax.set_title("(b) Homophily vs GNN improvement", pad=4)
        ax.annotate(
            f"Spearman ρ = {rho:.4f}\np = {pv:.3f}  (n = {len(x)})",
            xy=(0.97, 0.97), xycoords="axes fraction",
            ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8),
        )
    else:
        # Fallback: show Spearman stats as text
        ax.set_axis_off()
        text = (
            "Spearman correlation:\nbehavioral homophily vs GNN improvement\n\n"
        )
        for _, row in corr_df.iterrows():
            text += f"{row['feature']}:\n  ρ = {row['spearman_rho']:.4f},  p = {row['pvalue']:.3f}\n\n"
        ax.text(0.1, 0.5, text, transform=ax.transAxes, fontsize=8.5,
                va="center", family="monospace")
        ax.set_title("(b) Spearman ρ (homophily vs improvement)", pad=4)

    fig.tight_layout(w_pad=2.5)
    out = FIGS_DIR / f"fig2_homophily.{fmt}"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 3: bias decomposition ──────────────────────────────────────────────

def fig3_bias(dpi: int, fmt: str) -> None:
    bp = pd.read_csv(TABLES_DIR / "bias_per_building.csv")
    summary = pd.read_csv(TABLES_DIR / "bias_decomposition_summary.csv")

    # Use seed 42 (first available)
    bp42 = bp[bp["seed"] == 42].copy()

    oracle_bias = bp42["oracle_bias"].values
    bias_frac = bp42["bias_fraction"].clip(-0.5, 1.5).values  # cap outliers for display

    s_vals = summary.set_index("analysis")["value"]
    frac_mean = float(s_vals.get("oracle_bias_fraction", bp42["bias_fraction"].mean()))
    r2 = float(s_vals.get("metadata_regression_r2", -1.71))
    within_pct = float(s_vals.get("within_site_variance_pct", 89.4))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Panel A: oracle bias distribution
    ax = axes[0]
    bins = np.linspace(oracle_bias.min() - 0.001, oracle_bias.max() + 0.001, 40)
    ax.hist(oracle_bias, bins=bins, color=C_MLP, alpha=0.75, edgecolor="white", lw=0.4)
    ax.axvline(0, color="#333333", lw=1.0, ls="--")
    ax.axvline(oracle_bias.mean(), color=C_GNN, lw=1.2, ls="-",
               label=f"Mean = {oracle_bias.mean():.4f}")

    high_bias_pct = (np.abs(oracle_bias) > 0.005).mean() * 100
    ax.set_xlabel("Oracle bias per building (log-scale kWh/m²)")
    ax.set_ylabel("Count")
    ax.set_title("(a) Building-level oracle bias", pad=4)
    ax.legend(frameon=False)
    ax.annotate(
        f"{high_bias_pct:.0f}% of buildings\nhave |bias| > 0.005",
        xy=(0.97, 0.97), xycoords="axes fraction",
        ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8),
    )

    # Panel B: bias fraction distribution
    ax = axes[1]
    bins2 = np.linspace(-0.4, 1.2, 40)
    ax.hist(bias_frac, bins=bins2, color=C_GNN, alpha=0.75, edgecolor="white", lw=0.4)
    ax.axvline(frac_mean, color=C_MLP, lw=1.2, ls="-",
               label=f"Mean = {frac_mean:.3f}")
    ax.axvline(0, color="#333333", lw=0.8, ls="--")

    ax.set_xlabel("Bias fraction of MAE per building")
    ax.set_ylabel("Count")
    ax.set_title("(b) Fraction of error attributable to offset", pad=4)
    ax.legend(frameon=False)
    ax.annotate(
        f"Within-site variance: {within_pct:.1f}%\nMeta. R² (bias prediction): {r2:.2f}",
        xy=(0.97, 0.97), xycoords="axes fraction",
        ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8),
    )

    fig.tight_layout(w_pad=2.0)
    out = FIGS_DIR / f"fig3_bias_decomposition.{fmt}"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 4: graph ablation ──────────────────────────────────────────────────

def fig4_graph_ablation(dpi: int, fmt: str) -> None:
    abl_path = TABLES_DIR / "metadata_only_graph_ablation_p1_sample12h.csv"
    if not abl_path.exists():
        print("  Skipping Fig 4 — ablation file not found")
        return

    df = pd.read_csv(abl_path)

    # Extract feature set from filename (k5_semantic vs k5_all)
    def _feat_set(fname: str) -> str:
        if isinstance(fname, str) and "_k5_semantic_" in fname:
            return "sem."
        return "all ft."

    def _label(row: pd.Series) -> str:
        m = row["model"]
        g = row["graph"]
        fname = row.get("file", "")
        if "mlp" in m and "graphsage" not in m:
            return "MLP (no graph)"
        g_map = {"g_semantic": "G-semantic", "g_random": "G-random",
                 "g_all": "G-all", "g_anti": "G-anti"}
        gname = g_map.get(g, g)
        fs = _feat_set(fname)
        gate = "+gate" if "rg" in m else ""
        return f"GNN{gate} {gname} [{fs}]"

    df["label"] = df.apply(_label, axis=1)

    # Keep best MLP and one representative per graph type (lowest MAE)
    mlp_best = df[df["label"] == "MLP (no graph)"].sort_values("macro_mae").head(1)
    gnn_df = df[df["label"] != "MLP (no graph)"]
    # Pick the best (lowest MAE) variant for each graph type to avoid clutter
    gnn_best = (
        gnn_df.assign(graph_key=gnn_df["graph"] + gnn_df["model"].str.contains("rg").map({True: "_gate", False: ""}))
        .sort_values("macro_mae")
        .drop_duplicates(subset=["graph_key"])
    )
    plot_df = pd.concat([mlp_best, gnn_best], ignore_index=True).sort_values("macro_mae")

    labels = plot_df["label"].tolist()
    maes = plot_df["macro_mae"].values
    ntrs = pd.to_numeric(plot_df["negative_transfer_rate"], errors="coerce").values

    color_map = {
        "MLP (no graph)": C_MLP,
        "G-random": "#ff7f00",
        "G-semantic": C_GNN,
        "G-all": "#6a3d9a",
        "G-anti": "#e31a1c",
    }

    def _bar_color(lab: str) -> str:
        for key, c in color_map.items():
            if key in lab:
                return c
        return "#888888"

    colors = [_bar_color(lab) for lab in labels]

    fig, ax = plt.subplots(figsize=(7.0, max(2.8, len(labels) * 0.52)))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, maes, color=colors, height=0.55, edgecolor="white", lw=0.5)

    x_max = maes.max() * 1.12
    ax.set_xlim(0, x_max)

    # MAE value labels
    for bar, m in zip(bars, maes):
        ax.text(m + x_max * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{m:.5f}", va="center", ha="left", fontsize=7.5)

    # NTR inside bar (white text)
    for i, ntr in enumerate(ntrs):
        if not np.isnan(ntr):
            ax.text(x_max * 0.008, i, f"NTR = {ntr:.0%}",
                    va="center", ha="left", fontsize=6.5, color="white", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Macro-MAE (cold-start, 0 days)")
    ax.set_title("(a) Graph ablation — metadata-only cold-start (P1)", pad=5)
    ax.invert_yaxis()

    # Legend below chart
    legend_patches = [
        mpatches.Patch(color=C_MLP, label="MLP — no graph"),
        mpatches.Patch(color="#ff7f00", label="GNN — random graph (control)"),
        mpatches.Patch(color=C_GNN, label="GNN — semantic graph"),
        mpatches.Patch(color="#6a3d9a", label="GNN — G-all"),
        mpatches.Patch(color="#e31a1c", label="GNN — anti-homophilic (control)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", frameon=True,
               framealpha=0.95, edgecolor="#cccccc", fontsize=7.5,
               ncol=3, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    out = FIGS_DIR / f"fig4_graph_ablation.{fmt}"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"  Saved {out}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    parser.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4],
                        help="Which figures to generate (e.g. --figs 1 3)")
    args = parser.parse_args()

    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    dispatch = {
        1: fig1_fewshot_curve,
        2: fig2_homophily,
        3: fig3_bias,
        4: fig4_graph_ablation,
    }
    for idx in args.figs:
        print(f"Generating Figure {idx}…")
        dispatch[idx](args.dpi, args.fmt)

    print(f"\nAll figures written to {FIGS_DIR}/")


if __name__ == "__main__":
    main()
