from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
BDG2_DIR = (
    REPO_DIR
    / "4_edifici_inteligent"
    / "datasets_edificios"
    / "BDG2"
    / "building-data-genome-project-2"
)

ELECTRICITY_PATH = BDG2_DIR / "data" / "meters" / "cleaned" / "electricity_cleaned.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
GRAPHS_DIR = PROJECT_DIR / "data" / "processed" / "graphs"
TABLES_DIR = PROJECT_DIR / "results" / "tables"


def load_train_profiles(sample_every_hours: int, train_end: str) -> tuple[pd.DataFrame, dict[str, int]]:
    train = pd.read_csv(SPLITS_DIR / "p1_train_buildings.csv")
    buildings = train["building_id"].tolist()
    metadata = pd.read_csv(PROCESSED_DIR / "d_clean_buildings.csv").set_index("building_id")
    electricity = pd.read_csv(ELECTRICITY_PATH, usecols=["timestamp"] + buildings, parse_dates=["timestamp"])
    electricity = electricity[electricity["timestamp"] < pd.Timestamp(train_end)].copy()
    if sample_every_hours > 1:
        electricity = electricity[electricity["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    values = electricity.set_index("timestamp")[buildings].astype("float32")
    for building in buildings:
        sqm = float(metadata.loc[building, "sqm"])
        values[building] = np.log1p(values[building].clip(lower=0) / sqm)
    return values, {building: idx for idx, building in enumerate(values.columns)}


def edge_behavior_stats(edges: pd.DataFrame, profiles: pd.DataFrame, index: dict[str, int]) -> dict[str, float | int]:
    train_edges = edges[edges["source"].isin(index) & edges["target"].isin(index)].copy()
    if train_edges.empty:
        return {
            "train_train_edges": 0,
            "behavior_mae_mean": np.nan,
            "behavior_mae_median": np.nan,
            "behavior_corr_mean": np.nan,
            "behavior_corr_median": np.nan,
        }
    matrix = profiles.to_numpy(dtype="float32")
    maes = []
    corrs = []
    for row in train_edges.itertuples(index=False):
        i = index[row.source]
        j = index[row.target]
        a = matrix[:, i]
        b = matrix[:, j]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 24:
            continue
        a_valid = a[mask]
        b_valid = b[mask]
        maes.append(float(np.mean(np.abs(a_valid - b_valid))))
        a_centered = a_valid - a_valid.mean()
        b_centered = b_valid - b_valid.mean()
        denom = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
        if denom > 0:
            corrs.append(float(np.dot(a_centered, b_centered) / denom))
    return {
        "train_train_edges": len(train_edges),
        "behavior_mae_mean": float(np.mean(maes)) if maes else np.nan,
        "behavior_mae_median": float(np.median(maes)) if maes else np.nan,
        "behavior_corr_mean": float(np.mean(corrs)) if corrs else np.nan,
        "behavior_corr_median": float(np.median(corrs)) if corrs else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure behavioral homophily on train-train graph edges.")
    parser.add_argument("--sample-every-hours", type=int, default=6)
    parser.add_argument("--train-end", default="2016-11-01")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    profiles, index = load_train_profiles(args.sample_every_hours, args.train_end)
    rows = []
    for path in sorted(GRAPHS_DIR.glob("*_edges.csv")):
        stem = path.stem.replace("_edges", "")
        graph, k_text = stem.rsplit("_k", 1)
        edges = pd.read_csv(path)
        stats = edge_behavior_stats(edges, profiles, index)
        rows.append({"graph": graph, "k": int(k_text), **stats})
    summary = pd.DataFrame(rows).sort_values(["k", "graph"])
    out = TABLES_DIR / f"metadata_graph_behavior_homophily_sample{args.sample_every_hours}h.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote behavior homophily to {out}")


if __name__ == "__main__":
    main()
