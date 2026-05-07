"""Deep behavioral homophily analysis for the paper.

Extends the aggregate homophily CSV by computing:
  1. Per-building behavioral correlation (consumption similarity with graph neighbors)
     split by edge type: train-train, test-train, test-test.
  2. Spearman correlation between per-building behavioral homophily and GNN improvement.
  3. Comparison table: metadata similarity vs behavioral homophily by graph type.

The key question: do test buildings have LOWER behavioral homophily with their
training neighbors than training-training pairs? That would directly explain
why the graph fails for cold-start.

Usage:
    python src/analysis/homophily_deep.py

Output:
    results/tables/homophily_edge_type_comparison.csv   -- train-train vs test-train homophily
    results/tables/homophily_per_building.csv           -- per building mean behavioral corr
    results/tables/homophily_improvement_correlation.csv -- corr with GNN improvement
"""
from __future__ import annotations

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
GRAPHS_DIR = PROCESSED_DIR / "graphs"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"

ELECTRICITY_PATH = (
    PROJECT_DIR.parent
    / "4_edifici_inteligent"
    / "datasets_edificios"
    / "BDG2"
    / "building-data-genome-project-2"
    / "data"
    / "meters"
    / "cleaned"
    / "electricity_cleaned.csv"
)

GRAPH_NAME = "g_all_nosite"
K = 10
TRAIN_END = pd.Timestamp("2016-11-01")
# Use the pre-cutoff period for all buildings so test buildings have data too
CORR_START = pd.Timestamp("2015-01-01")
CORR_END = pd.Timestamp("2016-11-01")


def load_splits() -> tuple[set[str], set[str], set[str]]:
    train = set(pd.read_csv(SPLITS_DIR / "p1_train_buildings.csv")["building_id"])
    valid = set(pd.read_csv(SPLITS_DIR / "p1_valid_buildings.csv")["building_id"])
    test = set(pd.read_csv(SPLITS_DIR / "p1_test_buildings.csv")["building_id"])
    return train, valid, test


def load_consumption_matrix(buildings: list[str]) -> pd.DataFrame:
    """Load hourly electricity and transform to the model target log1p(kWh/sqm)."""
    print(f"  Loading electricity for {len(buildings)} buildings...")
    needed = [b for b in buildings if b]
    df = pd.read_csv(
        ELECTRICITY_PATH,
        usecols=["timestamp"] + needed,
        parse_dates=["timestamp"],
    )
    df = df[(df["timestamp"] >= CORR_START) & (df["timestamp"] < CORR_END)]
    df = df.set_index("timestamp")
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv", usecols=["building_id", "sqm"])
    sqm = metadata.set_index("building_id")["sqm"].astype(float)
    for col in df.columns:
        if col in sqm.index and pd.notna(sqm.loc[col]) and float(sqm.loc[col]) > 0:
            df[col] = df[col] / float(sqm.loc[col])
        else:
            df[col] = np.nan
    # Drop columns with >50% missing
    df = df.loc[:, df.isna().mean() < 0.5]
    # Log-transform, matching the model target.
    df = np.log1p(df.clip(lower=0))
    return df


def pairwise_corr(series_a: pd.Series, series_b: pd.Series) -> float:
    """Pearson correlation on overlapping non-null timestamps."""
    both = pd.concat([series_a, series_b], axis=1).dropna()
    if len(both) < 20:
        return np.nan
    r, _ = stats.pearsonr(both.iloc[:, 0], both.iloc[:, 1])
    return float(r)


def compute_edge_homophily(
    edges: pd.DataFrame,
    consumption: pd.DataFrame,
    train_set: set[str],
    test_set: set[str],
) -> pd.DataFrame:
    """Compute behavioral correlation for each edge and classify by type."""
    rows = []
    available = set(consumption.columns)

    for _, row in edges.iterrows():
        src, tgt = row["source"], row["target"]
        if src not in available or tgt not in available:
            continue

        r = pairwise_corr(consumption[src], consumption[tgt])
        if np.isnan(r):
            continue

        # Edge type from the perspective of the target (the query building)
        if tgt in train_set and src in train_set:
            etype = "train-train"
        elif tgt in test_set and src in train_set:
            etype = "test-train"
        elif tgt in test_set and src in test_set:
            etype = "test-test"
        else:
            etype = "other"

        rows.append(dict(
            source=src, target=tgt,
            distance=row.get("distance", np.nan),
            behavioral_corr=r,
            edge_type=etype,
        ))

    return pd.DataFrame(rows)


def per_building_homophily(edge_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean behavioral correlation per target building."""
    rows = []
    for bid, grp in edge_df.groupby("target"):
        rows.append(dict(
            building_id=bid,
            n_neighbors=len(grp),
            mean_behavioral_corr=grp["behavioral_corr"].mean(),
            median_behavioral_corr=grp["behavioral_corr"].median(),
            mean_distance=grp["distance"].mean() if "distance" in grp.columns else np.nan,
            edge_type=grp["edge_type"].iloc[0],
        ))
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading splits...")
    train_set, valid_set, test_set = load_splits()
    all_buildings = sorted(train_set | valid_set | test_set)

    print("Loading graph edges...")
    edge_path = GRAPHS_DIR / f"{GRAPH_NAME}_k{K}_edges.csv"
    edges = pd.read_csv(edge_path)
    print(f"  {len(edges)} edges loaded.")

    # Only keep edges where at least one end is train or test
    relevant = edges[
        (edges["source"].isin(train_set | test_set)) &
        (edges["target"].isin(train_set | test_set))
    ].copy()
    print(f"  {len(relevant)} edges after filtering to train+test buildings.")

    needed_buildings = sorted(
        set(relevant["source"].tolist() + relevant["target"].tolist())
    )

    consumption = load_consumption_matrix(needed_buildings)
    print(f"  Consumption matrix: {consumption.shape[0]} timestamps × {consumption.shape[1]} buildings.")

    print("Computing per-edge behavioral correlation (this takes a few minutes)...")
    edge_homophily = compute_edge_homophily(relevant, consumption, train_set, test_set)
    print(f"  {len(edge_homophily)} edges with valid correlation.")

    # --- Table 1: edge-type comparison ---
    summary = (
        edge_homophily.groupby("edge_type")["behavioral_corr"]
        .agg(n="count", mean="mean", median="median", std="std")
        .reset_index()
    )
    summary.to_csv(TABLES_DIR / "homophily_edge_type_comparison.csv", index=False)

    print("\n=== Behavioral homophily by edge type ===")
    print(summary.to_string(index=False))

    # --- Table 2: per-building homophily ---
    per_bld = per_building_homophily(edge_homophily)
    per_bld.to_csv(TABLES_DIR / "homophily_per_building.csv", index=False)

    # --- Table 3: correlation with GNN improvement ---
    diag_path = TABLES_DIR / "diagnostic_transfer_by_building.csv"
    if diag_path.exists():
        diag = pd.read_csv(diag_path)
        # Use seed 42 as reference
        ref = diag[diag["seed"] == 42][["building_id", "delta_mae", "relative_improvement"]].copy()

        merged = ref.merge(
            per_bld[["building_id", "mean_behavioral_corr", "mean_distance"]],
            on="building_id",
            how="inner",
        ).dropna()

        corr_rows = []
        for feat in ["mean_behavioral_corr", "mean_distance"]:
            valid = merged[["relative_improvement", feat]].dropna()
            if len(valid) < 20:
                continue
            rho, pval = stats.spearmanr(valid["relative_improvement"], valid[feat])
            corr_rows.append(dict(
                feature=feat,
                n=len(valid),
                spearman_rho=round(float(rho), 4),
                pvalue=round(float(pval), 4),
                significant_05=bool(pval < 0.05),
            ))

        if corr_rows:
            corr_df = pd.DataFrame(corr_rows)
            corr_df.to_csv(TABLES_DIR / "homophily_improvement_correlation.csv", index=False)
            print("\n=== Spearman: GNN improvement vs behavioral homophily ===")
            print(corr_df.to_string(index=False))
    else:
        print(f"\n  Skipping improvement correlation (file not found: {diag_path})")

    # --- Summary for paper ---
    print("\n=== Key numbers for paper ===")
    for etype in ["train-train", "test-train"]:
        sub = edge_homophily[edge_homophily["edge_type"] == etype]
        if not sub.empty:
            print(
                f"  {etype}: n={len(sub)}  "
                f"mean_corr={sub['behavioral_corr'].mean():.3f}  "
                f"median_corr={sub['behavioral_corr'].median():.3f}"
            )

    print(f"\nWrote to {TABLES_DIR}")


if __name__ == "__main__":
    main()
