from __future__ import annotations

import argparse
import math
import sys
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
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.tabular_features import (  # noqa: E402
    add_calendar_features,
    add_static_features,
    add_weather_features,
    base_feature_columns,
    categorical_columns,
)


ELECTRICITY_PATH = BDG2_DIR / "data" / "meters" / "cleaned" / "electricity_cleaned.csv"
WEATHER_PATH = BDG2_DIR / "data" / "weather" / "weather.csv"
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


def wide_to_long(electricity: pd.DataFrame, buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    df = electricity.melt(id_vars="timestamp", value_vars=buildings, var_name="building_id", value_name="kwh")
    df = df.dropna(subset=["kwh"])
    meta_cols = [
        "building_id",
        "site_id",
        "primaryspaceusage",
        "sub_primaryspaceusage",
        "sqm",
        "lat",
        "lng",
    ]
    df = df.merge(metadata[meta_cols], on="building_id", how="left")
    df = df[(df["sqm"].notna()) & (df["sqm"] > 0)].copy()
    df["target"] = np.log1p(df["kwh"].clip(lower=0) / df["sqm"])
    return df.drop(columns=["kwh"])


def make_feature_frame(electricity: pd.DataFrame, buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    df = wide_to_long(electricity, buildings, metadata)
    df = add_static_features(df)
    df = add_calendar_features(df)
    df = add_weather_features(df, WEATHER_PATH)
    return df


def select_features(feature_set: str) -> tuple[list[str], list[str]]:
    feature_cols = base_feature_columns()
    categorical_cols = categorical_columns()
    if feature_set == "semantic":
        blocked = {"site_id", "lat", "lng"}
        feature_cols = [col for col in feature_cols if col not in blocked]
        categorical_cols = [col for col in categorical_cols if col not in blocked]
    feature_cols = feature_cols + [
        "neighbor_profile",
        "neighbor_weight",
        "neighbor_count",
        "neighbor_profile_available",
    ]
    return feature_cols, categorical_cols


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


def add_time_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["profile_month"] = out["timestamp"].dt.month.astype("int16")
    out["profile_dayofweek"] = out["timestamp"].dt.dayofweek.astype("int16")
    out["profile_hour"] = out["timestamp"].dt.hour.astype("int16")
    return out


def build_profiles(train_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, float]:
    train_df = add_time_keys(train_df)
    profile = train_df.groupby(["building_id", "profile_month", "profile_dayofweek", "profile_hour"])["target"].median()
    fallback = train_df.groupby("building_id")["target"].median()
    global_fallback = float(train_df["target"].median())
    return profile, fallback, global_fallback


def attach_neighbor_profile(
    df: pd.DataFrame,
    profile: pd.Series,
    fallback: pd.Series,
    global_fallback: float,
    neighbor_map: dict[str, list[tuple[str, float]]],
) -> pd.DataFrame:
    df = add_time_keys(df)
    neighbor_profile = np.empty(len(df), dtype="float32")
    neighbor_weight = np.empty(len(df), dtype="float32")
    neighbor_count = np.empty(len(df), dtype="float32")
    available = np.empty(len(df), dtype="float32")
    building_ids = df["building_id"].to_numpy()
    months = df["profile_month"].to_numpy()
    dows = df["profile_dayofweek"].to_numpy()
    hours = df["profile_hour"].to_numpy()
    for idx, building_id in enumerate(building_ids):
        weighted_sum = 0.0
        weight_total = 0.0
        count = 0
        for neighbor, weight in neighbor_map.get(building_id, []):
            value = profile.get((neighbor, int(months[idx]), int(dows[idx]), int(hours[idx])), fallback.get(neighbor, global_fallback))
            if pd.notna(value):
                weighted_sum += weight * float(value)
                weight_total += weight
                count += 1
        if weight_total > 0:
            neighbor_profile[idx] = weighted_sum / weight_total
            available[idx] = 1.0
        else:
            neighbor_profile[idx] = global_fallback
            available[idx] = 0.0
        neighbor_weight[idx] = weight_total
        neighbor_count[idx] = count
    out = df.copy()
    out["neighbor_profile"] = neighbor_profile
    out["neighbor_weight"] = neighbor_weight
    out["neighbor_count"] = neighbor_count
    out["neighbor_profile_available"] = available
    return out


def fit_predict_lightgbm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    seed: int,
    max_train_rows: int,
) -> np.ndarray:
    from lightgbm import LGBMRegressor

    train_model = train_df.dropna(subset=["target"]).copy()
    test_model = test_df.copy()
    for col in categorical_cols:
        train_model[col] = train_model[col].fillna("missing").astype("category")
        test_model[col] = test_model[col].fillna("missing").astype("category")
    if max_train_rows > 0 and len(train_model) > max_train_rows:
        train_model = train_model.sample(n=max_train_rows, random_state=seed)
    model = LGBMRegressor(
        objective="regression_l1",
        n_estimators=320,
        learning_rate=0.035,
        num_leaves=96,
        min_child_samples=80,
        subsample=0.90,
        colsample_bytree=0.90,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        force_col_wise=True,
    )
    model.fit(
        train_model[feature_cols],
        train_model["target"],
        categorical_feature=categorical_cols,
    )
    return model.predict(test_model[feature_cols])


def per_building_metrics(df: pd.DataFrame, model: str, graph: str, k: int) -> pd.DataFrame:
    rows = []
    valid = df.dropna(subset=["target", "prediction"])
    for building_id, group in valid.groupby("building_id", sort=False):
        rows.append(
            {
                "model": model,
                "graph": graph,
                "k": k,
                "regime": "metadata_only",
                "building_id": building_id,
                "n": len(group),
                "mae": mean_absolute_error(group["target"], group["prediction"]),
                "rmse": math.sqrt(mean_squared_error(group["target"], group["prediction"])),
                "neighbor_available": group["neighbor_profile_available"].mean(),
                "neighbor_weight": group["neighbor_weight"].mean(),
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
        mean_neighbor_available=("neighbor_available", "mean"),
        mean_neighbor_weight=("neighbor_weight", "mean"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LightGBM metadata-only with train-neighbor prototype features.")
    parser.add_argument("--graph", default="g_all_nosite")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--feature-set", default="all", choices=["all", "semantic"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--max-train-rows", type=int, default=350_000)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--distance-weighted", action="store_true")
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--baseline", default="metrics_by_building_lightgbm_regimes_p1_sample12h.csv")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train_buildings = read_split("train")["building_id"].tolist()
    test_buildings = read_split("test")["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + test_buildings))
    metadata = pd.read_csv(PROCESSED_DIR / "d_clean_buildings.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    print("Loading electricity...")
    electricity = read_electricity(all_buildings, args.sample_every_hours)
    train_mask = electricity["timestamp"] < pd.Timestamp(args.train_end)
    test_mask = electricity["timestamp"] >= pd.Timestamp(args.test_start)
    print("Building feature frames...")
    train_df = make_feature_frame(electricity.loc[train_mask], train_buildings, metadata)
    test_df = make_feature_frame(electricity.loc[test_mask], test_buildings, metadata)
    print("Building train-neighbor profiles...")
    profile, fallback, global_fallback = build_profiles(train_df)
    neighbor_map = load_neighbor_map(args.graph, args.k, set(train_buildings), args.distance_weighted, args.tau)
    train_df = attach_neighbor_profile(train_df, profile, fallback, global_fallback, neighbor_map)
    test_df = attach_neighbor_profile(test_df, profile, fallback, global_fallback, neighbor_map)
    feature_cols, categorical_cols = select_features(args.feature_set)
    print("Training LightGBM with neighbor prototype features...")
    test_df["prediction"] = fit_predict_lightgbm(
        train_df,
        test_df,
        feature_cols,
        categorical_cols,
        args.seed,
        args.max_train_rows,
    )
    model_name = "lightgbm_neighbor_profile_dw" if args.distance_weighted else "lightgbm_neighbor_profile"
    per_building = per_building_metrics(test_df, model_name, args.graph, args.k)
    baseline_path = TABLES_DIR / args.baseline
    if args.baseline == "metrics_by_building_lightgbm_regimes_p1_sample12h.csv":
        baseline = pd.read_csv(baseline_path)
        baseline = baseline[baseline["model"].eq("lightgbm_metadata_only")][["building_id", "mae"]]
        tmp = TABLES_DIR / "_tmp_lightgbm_metadata_only_baseline.csv"
        baseline.to_csv(tmp, index=False)
        baseline_path = tmp
    per_building = add_baseline_transfer(per_building, baseline_path)
    summary = summarize(per_building)
    suffix = f"{args.graph}_k{args.k}_{args.feature_set}_sample{args.sample_every_hours}h_seed{args.seed}"
    if args.distance_weighted:
        suffix += f"_dw_tau{args.tau:g}"
    test_df[["building_id", "timestamp", "target", "prediction", "neighbor_profile", "neighbor_weight", "neighbor_count"]].to_csv(
        TABLES_DIR / f"predictions_lightgbm_neighbor_profile_p1_{suffix}.csv",
        index=False,
    )
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_lightgbm_neighbor_profile_p1_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"baseline_lightgbm_neighbor_profile_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
