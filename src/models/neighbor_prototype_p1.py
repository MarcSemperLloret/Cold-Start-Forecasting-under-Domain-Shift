from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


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
GRAPHS_DIR = PROJECT_DIR / "data" / "processed" / "graphs"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS_DIR / f"p1_{name}_buildings.csv")


def read_electricity(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    df = pd.read_csv(ELECTRICITY_PATH, usecols=["timestamp"] + buildings, parse_dates=["timestamp"])
    if sample_every_hours > 1:
        df = df[df["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    return df


def make_long(electricity: pd.DataFrame, buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    df = electricity.melt(id_vars="timestamp", value_vars=buildings, var_name="building_id", value_name="kwh")
    df = df.dropna(subset=["kwh"])
    df = df.merge(metadata[["building_id", "sqm"]], on="building_id", how="left")
    df = df[(df["sqm"].notna()) & (df["sqm"] > 0)].copy()
    df["target"] = np.log1p(df["kwh"].clip(lower=0) / df["sqm"])
    df["month"] = df["timestamp"].dt.month.astype("int16")
    df["dayofweek"] = df["timestamp"].dt.dayofweek.astype("int16")
    df["hour"] = df["timestamp"].dt.hour.astype("int16")
    return df.drop(columns=["kwh", "sqm"])


def load_neighbor_map(
    graph_name: str,
    k: int,
    train_buildings: set[str],
    distance_weighted: bool,
    tau: float,
) -> dict[str, list[tuple[str, float]]]:
    edges = pd.read_csv(GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv")
    neighbors: dict[str, list[tuple[str, float]]] = {}

    def add(target: str, source: str, distance: float) -> None:
        if source not in train_buildings:
            return
        weight = float(np.exp(-max(distance, 0.0) / max(tau, 1e-6))) if distance_weighted else 1.0
        neighbors.setdefault(target, []).append((source, weight))

    for row in edges.itertuples(index=False):
        distance = float(row.distance) if pd.notna(row.distance) else 1.0
        add(row.target, row.source, distance)
        add(row.source, row.target, distance)
    return neighbors


def build_profiles(train_long: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    profile = (
        train_long.groupby(["building_id", "month", "dayofweek", "hour"], as_index=False)["target"]
        .median()
        .rename(columns={"target": "profile_target"})
    )
    fallback = train_long.groupby("building_id")["target"].median()
    return profile, fallback


def predict_from_neighbor_profiles(
    target_frame: pd.DataFrame,
    profile: pd.DataFrame,
    fallback: pd.Series,
    neighbor_map: dict[str, list[tuple[str, float]]],
    global_fallback: float,
) -> pd.DataFrame:
    profile_index = profile.set_index(["building_id", "month", "dayofweek", "hour"])["profile_target"]
    rows = []
    for row in target_frame.itertuples(index=False):
        weighted_sum = 0.0
        weight_total = 0.0
        for neighbor, weight in neighbor_map.get(row.building_id, []):
            key = (neighbor, row.month, row.dayofweek, row.hour)
            value = profile_index.get(key, fallback.get(neighbor, global_fallback))
            if pd.notna(value):
                weighted_sum += weight * float(value)
                weight_total += weight
        prediction = weighted_sum / weight_total if weight_total > 0 else global_fallback
        rows.append(
            {
                "building_id": row.building_id,
                "timestamp": row.timestamp,
                "target": row.target,
                "prediction": prediction,
                "neighbor_weight": weight_total,
            }
        )
    return pd.DataFrame(rows)


def per_building_metrics(predictions: pd.DataFrame, model_name: str, graph_name: str, k: int) -> pd.DataFrame:
    rows = []
    for building_id, group in predictions.groupby("building_id", sort=False):
        rows.append(
            {
                "model": model_name,
                "graph": graph_name,
                "k": k,
                "regime": "metadata_only",
                "building_id": building_id,
                "n": len(group),
                "mae": mean_absolute_error(group["target"], group["prediction"]),
                "rmse": math.sqrt(mean_squared_error(group["target"], group["prediction"])),
                "mean_neighbor_weight": group["neighbor_weight"].mean(),
            }
        )
    return pd.DataFrame(rows)


def add_baseline_transfer(per_building: pd.DataFrame, baseline_path: Path) -> pd.DataFrame:
    if not baseline_path.exists():
        per_building["baseline_mae"] = np.nan
        per_building["relative_improvement"] = np.nan
        per_building["negative_transfer"] = np.nan
        return per_building
    baseline = pd.read_csv(baseline_path)[["building_id", "mae"]].rename(columns={"mae": "baseline_mae"})
    out = per_building.merge(baseline, on="building_id", how="left")
    out["relative_improvement"] = (out["baseline_mae"] - out["mae"]) / out["baseline_mae"]
    out["negative_transfer"] = out["mae"] > out["baseline_mae"]
    return out


def summarize(per_building: pd.DataFrame) -> pd.DataFrame:
    return per_building.groupby(["model", "graph", "k", "regime"], as_index=False).agg(
        n_buildings=("building_id", "nunique"),
        macro_mae=("mae", "mean"),
        macro_rmse=("rmse", "mean"),
        median_mae=("mae", "median"),
        p90_mae=("mae", lambda s: s.quantile(0.90)),
        negative_transfer_rate=("negative_transfer", "mean"),
        mean_relative_improvement=("relative_improvement", "mean"),
        median_relative_improvement=("relative_improvement", "median"),
        mean_neighbor_weight=("mean_neighbor_weight", "mean"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train-neighbor behavioral prototype baseline for P1 metadata-only.")
    parser.add_argument("--graph", default="g_semantic")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--distance-weighted", action="store_true")
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--baseline", default="metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_sample12h_seed42.csv")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train_buildings = read_split("train")["building_id"].tolist()
    test_buildings = read_split("test")["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + test_buildings))
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    electricity = read_electricity(all_buildings, args.sample_every_hours)
    long = make_long(electricity, all_buildings, metadata)
    train_long = long[(long["building_id"].isin(train_buildings)) & (long["timestamp"] < pd.Timestamp(args.train_end))].copy()
    test_long = long[(long["building_id"].isin(test_buildings)) & (long["timestamp"] >= pd.Timestamp(args.test_start))].copy()
    profile, fallback = build_profiles(train_long)
    global_fallback = float(train_long["target"].median())
    neighbor_map = load_neighbor_map(
        args.graph,
        args.k,
        set(train_buildings),
        args.distance_weighted,
        args.tau,
    )
    predictions = predict_from_neighbor_profiles(test_long, profile, fallback, neighbor_map, global_fallback)

    model_name = "neighbor_profile_dw" if args.distance_weighted else "neighbor_profile"
    per_building = per_building_metrics(predictions, model_name, args.graph, args.k)
    per_building = add_baseline_transfer(per_building, TABLES_DIR / args.baseline)
    summary = summarize(per_building)

    suffix = f"{args.graph}_k{args.k}_sample{args.sample_every_hours}h"
    if args.distance_weighted:
        suffix += f"_dw_tau{args.tau:g}"
    predictions.to_csv(TABLES_DIR / f"predictions_neighbor_profile_p1_{suffix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_neighbor_profile_p1_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"baseline_neighbor_profile_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
