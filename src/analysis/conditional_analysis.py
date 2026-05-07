"""
Conditional subgroup analysis: when does the metadata graph help?

For a CS journal, a pure negative result ("GNNs don't help") is weaker than
a *conditional* negative result that identifies the precise circumstances
under which graphs do or do not improve cold-start forecasting.

This script loads per-building GNN and MLP predictions from existing result
files, merges them with building metadata, and tests whether any subgroup
(usage type, building size quartile, climate zone, construction decade) shows
a statistically significant graph advantage.

Scientific question answered:
  "Given that metadata-graph priors do not produce robust aggregate gains,
   do they benefit any specific *category* of buildings?"

Methodology:
  For each subgroup G ⊆ test buildings:
    - Per-building relative improvement: RI_b = (MAE_MLP_b - MAE_GNN_b) / MAE_MLP_b
    - Wilcoxon signed-rank test: H0: median RI = 0
    - Report: mean RI, fraction of buildings where GNN wins, p-value, n

Usage:
    python src/analysis/conditional_analysis.py
    python src/analysis/conditional_analysis.py --seeds 42 7 123 --split-prefix p1

Output:
    results/tables/conditional_analysis_{prefix}.csv     -- full per-group table
    results/tables/conditional_summary_{prefix}.csv      -- publication-ready summary
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TABLES_DIR = PROJECT_DIR / "results" / "tables"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"


# ── Data loading ───────────────────────────────────────────────────────────────

def _load_per_building(
    pfx: str,
    seeds: list[int],
    node_feature_set: str = "semantic",
    sample_hours: int = 12,
    gnn_variant: str = "graphsage",
    gnn_graph: str = "g_all_nosite",
    gnn_k: int = 10,
    gnn_hidden: int = 128,
    gnn_dropout: float = 0.2,
) -> pd.DataFrame:
    """
    Load per-building MAE from existing result CSVs.

    Matches file naming convention of metadata_graph_p1.py.
    Falls back to any available seed if the exact file is missing.
    """
    rows = []
    missing_seeds = []

    for seed in seeds:
        # Try both naming conventions (with/without hidden-size prefix)
        mlp_candidates = [
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_metadata_mlp_g_self_k5"
            f"_{node_feature_set}_sample{sample_hours}h_seed{seed}.csv",
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_metadata_mlp_g_self_k5"
            f"_{node_feature_set}_h{gnn_hidden}_d{gnn_dropout:g}_sample{sample_hours}h_seed{seed}.csv",
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_metadata_mlp_g_self_k5"
            f"_{node_feature_set}_h64_d0.1_sample{sample_hours}h_seed{seed}.csv",
        ]
        mlp_path = next((p for p in mlp_candidates if p.exists()), None)

        gnn_candidates = [
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_{gnn_variant}_{gnn_graph}_k{gnn_k}"
            f"_{node_feature_set}_sample{sample_hours}h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_{gnn_variant}_{gnn_graph}_k{gnn_k}"
            f"_{node_feature_set}_h{gnn_hidden}_d{gnn_dropout:g}_sample{sample_hours}h_seed{seed}"
            f"_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
        ]
        gnn_path = next((p for p in gnn_candidates if p.exists()), None)

        if not mlp_path.exists() or gnn_path is None:
            missing_seeds.append(seed)
            continue

        mlp_df = pd.read_csv(mlp_path)[["building_id", "mae"]].rename(columns={"mae": "mlp_mae"})
        gnn_df = pd.read_csv(gnn_path)[["building_id", "mae"]].rename(columns={"mae": "gnn_mae"})
        merged = mlp_df.merge(gnn_df, on="building_id", how="inner")
        merged["seed"] = seed
        rows.append(merged)

    if missing_seeds:
        print(f"  [warn] Missing result files for seeds: {missing_seeds}")

    if not rows:
        raise FileNotFoundError(
            "No per-building result files found.  Run metadata_graph_p1.py first."
        )

    df = pd.concat(rows, ignore_index=True)
    df["ri"] = (df["mlp_mae"] - df["gnn_mae"]) / df["mlp_mae"].clip(lower=1e-9)
    df["gnn_wins"] = df["gnn_mae"] < df["mlp_mae"]
    return df


def _load_metadata(buildings: list[str]) -> pd.DataFrame:
    meta = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    meta = meta[meta["building_id"].isin(buildings)].copy()

    # Derived grouping variables
    meta["sqm_quartile"] = pd.qcut(
        meta["sqm"].clip(lower=1), q=4, labels=["Q1 (small)", "Q2", "Q3", "Q4 (large)"]
    )

    meta["yearbuilt_decade"] = (
        pd.to_numeric(meta["yearbuilt"], errors="coerce")
        .pipe(lambda s: (s // 10 * 10).astype("Int64"))
        .astype(str)
        .replace("<NA>", "unknown")
    )

    meta["climate_zone"] = meta.get("climate_classification", meta.get("climate_zone", meta["site_id"]))

    return meta


# ── Statistical tests ──────────────────────────────────────────────────────────

def _group_test(ri: pd.Series, gnn_wins: pd.Series) -> dict:
    """Per-group statistics for one seed or aggregated across seeds."""
    n = len(ri)
    if n < 5:
        return dict(n=n, mean_ri=np.nan, pct_wins=np.nan, wilcoxon_p=np.nan, ci_lo=np.nan, ci_hi=np.nan)

    mean_ri   = float(ri.mean())
    pct_wins  = float(gnn_wins.mean())

    # Wilcoxon signed-rank test: H0: median RI = 0
    try:
        _, p_val = stats.wilcoxon(ri.dropna(), zero_method="wilcox", alternative="two-sided")
    except ValueError:
        p_val = np.nan

    # 95% bootstrap CI on mean RI
    rng = np.random.default_rng(0)
    boot_means = [rng.choice(ri.dropna().to_numpy(), size=len(ri), replace=True).mean() for _ in range(2000)]
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    return dict(n=n, mean_ri=mean_ri, pct_wins=pct_wins, wilcoxon_p=p_val, ci_lo=ci_lo, ci_hi=ci_hi)


# ── Analysis ───────────────────────────────────────────────────────────────────

GROUPING_COLS = [
    ("primaryspaceusage",  "Usage type"),
    ("sqm_quartile",       "Building size"),
    ("yearbuilt_decade",   "Construction decade"),
    ("site_id",            "Site"),
]


def run_conditional_analysis(
    per_building: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    For each grouping variable, compute per-group GNN vs MLP statistics.

    Returns a DataFrame with columns:
        grouping_var, group_value, n, mean_ri, pct_wins, wilcoxon_p, ci_lo, ci_hi
    """
    # Average RI over seeds per building before testing
    avg = (
        per_building.groupby("building_id")
        .agg(ri=("ri", "mean"), gnn_wins=("gnn_wins", "mean"), mlp_mae=("mlp_mae", "mean"))
        .reset_index()
    )
    avg = avg.merge(metadata[["building_id"] + [c for c, _ in GROUPING_COLS]], on="building_id", how="left")

    rows = []

    # Overall (no grouping)
    r = _group_test(avg["ri"], avg["gnn_wins"] > 0.5)
    rows.append(dict(grouping_var="overall", group_value="all buildings", **r))

    for col, label in GROUPING_COLS:
        if col not in avg.columns:
            print(f"  [skip] column '{col}' not in metadata")
            continue
        for val, grp in avg.groupby(col, sort=True):
            r = _group_test(grp["ri"], grp["gnn_wins"] > 0.5)
            rows.append(dict(grouping_var=label, group_value=str(val), **r))

    return pd.DataFrame(rows)


def format_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Format for paper table: round numbers, flag significant groups."""
    out = df.copy()
    out["mean_ri_pct"]  = (out["mean_ri"]  * 100).round(1)
    out["ci_lo_pct"]    = (out["ci_lo"]    * 100).round(1)
    out["ci_hi_pct"]    = (out["ci_hi"]    * 100).round(1)
    out["pct_wins_pct"] = (out["pct_wins"] * 100).round(1)
    out["wilcoxon_p"]   = out["wilcoxon_p"].round(3)
    out["significant"]  = out["wilcoxon_p"] < 0.05

    return out[[
        "grouping_var", "group_value", "n",
        "mean_ri_pct", "ci_lo_pct", "ci_hi_pct",
        "pct_wins_pct", "wilcoxon_p", "significant",
    ]]


# ── Cross-seed Fisher combination ─────────────────────────────────────────────

def per_seed_wilcoxon(
    per_building: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Per-seed Wilcoxon test for each subgroup — enables Fisher combination.

    This mirrors the aggregate test in diagnostic_transfer.py but for subgroups.
    """
    per_building = per_building.merge(
        metadata[["building_id"] + [c for c, _ in GROUPING_COLS]],
        on="building_id", how="left",
    )
    rows = []
    for seed, seed_df in per_building.groupby("seed"):
        for col, label in GROUPING_COLS:
            if col not in seed_df.columns:
                continue
            for val, grp in seed_df.groupby(col, sort=True):
                ri = grp["ri"].dropna()
                if len(ri) < 5:
                    p_val = np.nan
                else:
                    try:
                        _, p_val = stats.wilcoxon(ri, zero_method="wilcox", alternative="two-sided")
                    except ValueError:
                        p_val = np.nan
                rows.append(dict(
                    seed=seed, grouping_var=label, group_value=str(val),
                    n=len(ri), mean_ri=float(ri.mean()) if len(ri) else np.nan,
                    wilcoxon_p=p_val,
                ))

    seed_df_out = pd.DataFrame(rows)

    # Fisher combination of p-values per group
    fisher_rows = []
    for (gvar, gval), grp in seed_df_out.groupby(["grouping_var", "group_value"]):
        ps = grp["wilcoxon_p"].dropna().to_numpy()
        if len(ps) >= 2:
            stat, fisher_p = stats.combine_pvalues(ps, method="fisher")
        elif len(ps) == 1:
            fisher_p = float(ps[0])
        else:
            fisher_p = np.nan
        fisher_rows.append(dict(
            grouping_var=gvar, group_value=gval,
            n_seeds=len(ps),
            fisher_p=fisher_p,
            mean_seed_ri=float(grp["mean_ri"].mean()),
        ))

    return pd.DataFrame(rows), pd.DataFrame(fisher_rows)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Conditional subgroup analysis: when does the graph help?")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123, 0, 99])
    parser.add_argument("--split-prefix", default="p1")
    parser.add_argument("--node-feature-set", default="semantic")
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--gnn-k", type=int, default=10)
    parser.add_argument("--gnn-hidden", type=int, default=128)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pfx = args.split_prefix

    print(f"Loading per-building results for prefix={pfx}, seeds={args.seeds} ...")
    per_building = _load_per_building(
        pfx, args.seeds,
        node_feature_set=args.node_feature_set,
        sample_hours=args.sample_every_hours,
        gnn_k=args.gnn_k,
        gnn_hidden=args.gnn_hidden,
    )
    print(f"  {len(per_building)} rows  ({per_building['building_id'].nunique()} buildings × {per_building['seed'].nunique()} seeds)")

    buildings = per_building["building_id"].unique().tolist()
    metadata = _load_metadata(buildings)
    print(f"  Metadata loaded: {len(metadata)} buildings")

    # Overall aggregate
    print("\n--- Overall GNN vs MLP ---")
    avg_ri = per_building.groupby("building_id")["ri"].mean()
    avg_wins = per_building.groupby("building_id")["gnn_wins"].mean()
    print(f"  mean RI across seeds:  {avg_ri.mean()*100:+.2f}%")
    print(f"  pct buildings GNN wins: {(avg_wins > 0.5).mean()*100:.1f}%")
    try:
        _, p = stats.wilcoxon(avg_ri.dropna(), zero_method="wilcox", alternative="two-sided")
        print(f"  Wilcoxon p (averaged over seeds): {p:.4f}")
    except Exception:
        pass

    # Conditional analysis
    print("\n--- Conditional analysis by subgroup ---")
    cond = run_conditional_analysis(per_building, metadata)
    summary = format_summary(cond)
    print(summary.to_string(index=False))

    # Per-seed Fisher combination
    print("\n--- Per-seed Wilcoxon + Fisher combination ---")
    per_seed_rows, fisher_df = per_seed_wilcoxon(per_building, metadata)
    # Show groups with Fisher p < 0.10 (anything that might be notable)
    notable = fisher_df[fisher_df["fisher_p"].fillna(1) < 0.10].sort_values("fisher_p")
    if notable.empty:
        print("  No subgroup reaches Fisher p < 0.10")
    else:
        print("  Groups with Fisher p < 0.10:")
        print(notable.to_string(index=False))

    # Save
    cond.to_csv(TABLES_DIR / f"conditional_analysis_{pfx}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"conditional_summary_{pfx}.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(TABLES_DIR / f"conditional_per_seed_{pfx}.csv", index=False)
    fisher_df.to_csv(TABLES_DIR / f"conditional_fisher_{pfx}.csv", index=False)

    # Final qualitative interpretation
    sig_groups = summary[summary["significant"] == True]
    print(f"\n=== Summary: {len(sig_groups)} / {len(summary)} subgroups reach Wilcoxon p < 0.05 ===")
    if sig_groups.empty:
        print("  Graph advantage is not significant in ANY tested subgroup.")
        print("  This extends the negative result: no metadata-defined category of buildings")
        print("  shows a robust advantage from graph-based priors.")
    else:
        print("  Significant subgroups:")
        print(sig_groups[["grouping_var", "group_value", "n", "mean_ri_pct", "wilcoxon_p"]].to_string(index=False))
        print("  Note: verify these survive multiple-testing correction (Bonferroni / BH).")

    print(f"\nWrote: conditional_analysis_{pfx}.csv, conditional_summary_{pfx}.csv, conditional_fisher_{pfx}.csv")


if __name__ == "__main__":
    main()
