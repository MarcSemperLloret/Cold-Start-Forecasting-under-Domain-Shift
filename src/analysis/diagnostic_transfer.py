"""Statistical analysis of GNN vs MLP per-building transfer.

Loads per-building metrics for MLP and edge-aware GNN (all available seeds),
runs Wilcoxon signed-rank tests, bootstrap CIs, and Spearman correlation
between improvement and local graph properties.

Usage:
    python src/analysis/diagnostic_transfer.py
    python src/analysis/diagnostic_transfer.py --seeds 42 7 123 0 99

Output:
    results/tables/diagnostic_transfer_stats.csv       -- Wilcoxon + CI per seed
    results/tables/diagnostic_transfer_by_building.csv -- per-building paired metrics
    results/tables/diagnostic_homophily_correlation.csv -- improvement vs graph features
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

TABLES_DIR = PROJECT_DIR / "results" / "tables"
GRAPHS_DIR = PROJECT_DIR / "data" / "processed" / "graphs"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"

ALL_SEEDS = [42, 7, 123, 0, 99]


def find_metrics_file(seed: int, model_type: str) -> Path | None:
    """Locate a per-building metrics file by seed, handling both old and new suffix formats."""
    if model_type == "mlp":
        patterns = [
            f"metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_sample12h_seed{seed}.csv",
            f"metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_h*_d*_sample12h_seed{seed}.csv",
        ]
    else:
        patterns = [
            f"metrics_by_building_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau*_edgeaware.csv",
            f"metrics_by_building_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_h*_d*_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau*_edgeaware.csv",
        ]
    for pat in patterns:
        matches = sorted(TABLES_DIR.glob(pat))
        if matches:
            return matches[0]
    return None


def load_all_seeds(seeds: list[int], model_type: str) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        path = find_metrics_file(seed, model_type)
        if path is None:
            print(f"  [{model_type}] seed={seed}: not found, skipping")
            continue
        df = pd.read_csv(path)
        df["seed"] = seed
        frames.append(df)
        print(f"  [{model_type}] seed={seed}: {len(df)} buildings from {path.name}")
    if not frames:
        raise FileNotFoundError(f"No {model_type} files found for seeds {seeds}")
    return pd.concat(frames, ignore_index=True)


def compute_per_building_graph_stats(
    graph_name: str, k: int, metadata: pd.DataFrame, train_buildings: set[str]
) -> pd.DataFrame:
    edge_path = GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv"
    if not edge_path.exists():
        print(f"  Graph edge file not found: {edge_path}")
        return pd.DataFrame()

    edges = pd.read_csv(edge_path)
    node_meta = metadata.set_index("building_id")
    both = pd.concat(
        [
            edges.rename(columns={"source": "building_id", "target": "neighbor"})[
                ["building_id", "neighbor", "distance"]
            ],
            edges.rename(columns={"target": "building_id", "source": "neighbor"})[
                ["building_id", "neighbor", "distance"]
            ],
        ],
        ignore_index=True,
    )
    rows = []
    for building_id, grp in both.groupby("building_id"):
        if building_id not in node_meta.index:
            continue
        own_use = node_meta.loc[building_id, "primaryspaceusage"] if "primaryspaceusage" in node_meta.columns else None
        neighbor_uses = [
            node_meta.loc[nb, "primaryspaceusage"]
            for nb in grp["neighbor"]
            if nb in node_meta.index and "primaryspaceusage" in node_meta.columns
        ]
        n_train = sum(1 for nb in grp["neighbor"] if nb in train_buildings)
        rows.append(
            {
                "building_id": building_id,
                "degree": len(grp),
                "mean_distance": grp["distance"].mean() if "distance" in grp.columns else np.nan,
                "local_homophily_use": (
                    float(np.mean([u == own_use for u in neighbor_uses]))
                    if (neighbor_uses and own_use is not None and pd.notna(own_use))
                    else np.nan
                ),
                "train_neighbor_fraction": n_train / max(len(grp), 1),
            }
        )
    return pd.DataFrame(rows)


def wilcoxon_gnn_wins(mlp_maes: np.ndarray, gnn_maes: np.ndarray) -> dict:
    diff = mlp_maes - gnn_maes  # positive = GNN wins
    result = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
    return {
        "n_buildings": int(len(diff)),
        "gnn_wins_pct": float(np.mean(diff > 0)),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": float(result.statistic),
        "wilcoxon_pvalue": float(result.pvalue),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    boot_means = np.array(
        [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    )
    return float(np.quantile(boot_means, alpha / 2)), float(np.quantile(boot_means, 1 - alpha / 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
    parser.add_argument("--graph", default="g_all_nosite")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    train_buildings = set(pd.read_csv(SPLITS_DIR / "p1_train_buildings.csv")["building_id"])

    print("Loading MLP metrics...")
    mlp_df = load_all_seeds(args.seeds, "mlp")
    print("Loading GNN metrics...")
    gnn_df = load_all_seeds(args.seeds, "gnn")

    available_seeds = sorted(set(mlp_df["seed"]) & set(gnn_df["seed"]))
    print(f"Seeds with both MLP and GNN: {available_seeds}")

    print("Computing per-building graph stats...")
    graph_stats = compute_per_building_graph_stats(args.graph, args.k, metadata, train_buildings)

    stat_rows = []
    by_building_parts = []

    for seed in available_seeds:
        mlp_s = (
            mlp_df[mlp_df["seed"] == seed][["building_id", "mae"]]
            .rename(columns={"mae": "mlp_mae"})
        )
        gnn_s = (
            gnn_df[gnn_df["seed"] == seed][["building_id", "mae", "relative_improvement", "negative_transfer"]]
            .rename(columns={"mae": "gnn_mae"})
        )
        paired = mlp_s.merge(gnn_s, on="building_id").dropna(subset=["mlp_mae", "gnn_mae"])
        paired["seed"] = seed
        paired["delta_mae"] = paired["mlp_mae"] - paired["gnn_mae"]
        paired["relative_improvement"] = paired["delta_mae"] / paired["mlp_mae"]

        if not graph_stats.empty:
            paired = paired.merge(graph_stats, on="building_id", how="left")

        by_building_parts.append(paired)

        wtest = wilcoxon_gnn_wins(paired["mlp_mae"].to_numpy(), paired["gnn_mae"].to_numpy())
        ri = paired["relative_improvement"].to_numpy()
        ci_lo, ci_hi = bootstrap_ci(ri)

        stat_rows.append(
            {
                "seed": seed,
                **wtest,
                "mean_relative_improvement": float(np.mean(ri)),
                "median_relative_improvement": float(np.median(ri)),
                "bootstrap_ci_lo_95": ci_lo,
                "bootstrap_ci_hi_95": ci_hi,
            }
        )

    stats_df = pd.DataFrame(stat_rows)
    by_building_df = pd.concat(by_building_parts, ignore_index=True)

    print("\n=== Wilcoxon + Bootstrap CI per seed ===")
    print(stats_df[["seed", "n_buildings", "gnn_wins_pct", "mean_relative_improvement",
                     "bootstrap_ci_lo_95", "bootstrap_ci_hi_95", "wilcoxon_pvalue"]].to_string(index=False))

    # Aggregate across seeds
    if len(available_seeds) > 1:
        agg = stats_df.agg(
            {
                "gnn_wins_pct": ["mean", "std"],
                "mean_relative_improvement": ["mean", "std"],
                "wilcoxon_pvalue": ["mean", "min"],
            }
        )
        print("\n=== Aggregate across seeds ===")
        print(agg)

    # Correlation analysis (use seed 42 if available, else first)
    ref_seed = 42 if 42 in available_seeds else available_seeds[0]
    ref = by_building_df[by_building_df["seed"] == ref_seed].copy()
    corr_cols = ["local_homophily_use", "mean_distance", "degree", "train_neighbor_fraction"]
    corr_rows = []
    for col in corr_cols:
        if col not in ref.columns:
            continue
        valid = ref[["relative_improvement", col]].dropna()
        if len(valid) < 20:
            continue
        rho, pval = stats.spearmanr(valid["relative_improvement"], valid[col])
        corr_rows.append(
            {
                "feature": col,
                "n": int(len(valid)),
                "spearman_rho": round(float(rho), 4),
                "pvalue": round(float(pval), 4),
                "significant_05": bool(pval < 0.05),
            }
        )

    if corr_rows:
        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(TABLES_DIR / "diagnostic_homophily_correlation.csv", index=False)
        print(f"\n=== Spearman: improvement vs graph features (seed={ref_seed}) ===")
        print(corr_df.to_string(index=False))

    stats_df.to_csv(TABLES_DIR / "diagnostic_transfer_stats.csv", index=False)
    by_building_df.to_csv(TABLES_DIR / "diagnostic_transfer_by_building.csv", index=False)
    print(f"\nWrote to {TABLES_DIR}")


if __name__ == "__main__":
    main()
