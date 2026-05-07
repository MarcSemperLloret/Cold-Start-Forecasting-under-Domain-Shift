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
    add_lag_features,
    add_static_features,
    add_weather_features,
    base_feature_columns,
    categorical_columns,
    context_feature_columns,
)


ELECTRICITY_PATH = BDG2_DIR / "data" / "meters" / "cleaned" / "electricity_cleaned.csv"
WEATHER_PATH = BDG2_DIR / "data" / "weather" / "weather.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS_DIR / f"p1_{name}_buildings.csv")


def read_electricity(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    usecols = ["timestamp"] + buildings
    df = pd.read_csv(ELECTRICITY_PATH, usecols=usecols, parse_dates=["timestamp"])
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


def make_feature_frame(
    electricity: pd.DataFrame,
    buildings: list[str],
    metadata: pd.DataFrame,
    with_context: bool,
) -> pd.DataFrame:
    df = wide_to_long(electricity, buildings, metadata)
    df = add_static_features(df)
    df = add_calendar_features(df)
    df = add_weather_features(df, WEATHER_PATH)
    if with_context:
        df = add_lag_features(df)
    return df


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
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=100,
        subsample=0.85,
        colsample_bytree=0.85,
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


def select_features(feature_set: str, with_context: bool) -> tuple[list[str], list[str]]:
    feature_cols = context_feature_columns() if with_context else base_feature_columns()
    categorical_cols = categorical_columns()
    if feature_set == "semantic":
        blocked = {"site_id", "lat", "lng"}
        feature_cols = [col for col in feature_cols if col not in blocked]
        categorical_cols = [col for col in categorical_cols if col not in blocked]
    return feature_cols, categorical_cols


def add_naive_predictions(electricity: pd.DataFrame, test_buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    wide = electricity[["timestamp"] + test_buildings].sort_values("timestamp").set_index("timestamp")
    daily = wide.shift(24)
    weekly = wide.shift(168)
    meta = metadata.set_index("building_id")
    rows = []
    for building_id in test_buildings:
        sqm = float(meta.loc[building_id, "sqm"])
        rows.append(
            pd.DataFrame(
                {
                    "timestamp": wide.index,
                    "building_id": building_id,
                    "target": np.log1p(wide[building_id].clip(lower=0) / sqm),
                    "naive_daily": np.log1p(daily[building_id].clip(lower=0) / sqm),
                    "naive_weekly": np.log1p(weekly[building_id].clip(lower=0) / sqm),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def per_building_metrics(df: pd.DataFrame, pred_col: str, model: str, regime: str) -> pd.DataFrame:
    rows = []
    valid = df.dropna(subset=["target", pred_col])
    for building_id, group in valid.groupby("building_id", sort=False):
        rows.append(
            {
                "model": model,
                "regime": regime,
                "building_id": building_id,
                "n": len(group),
                "mae": mean_absolute_error(group["target"], group[pred_col]),
                "rmse": math.sqrt(mean_squared_error(group["target"], group[pred_col])),
            }
        )
    return pd.DataFrame(rows)


def summarize_metrics(per_building: pd.DataFrame) -> pd.DataFrame:
    return (
        per_building.groupby(["model", "regime"], as_index=False)
        .agg(
            n_buildings=("building_id", "nunique"),
            macro_mae=("mae", "mean"),
            macro_rmse=("rmse", "mean"),
            median_mae=("mae", "median"),
            p90_mae=("mae", lambda s: s.quantile(0.90)),
        )
        .sort_values(["regime", "macro_mae"])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LightGBM P1 baselines by cold-start regime.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every-hours", type=int, default=6)
    parser.add_argument("--max-train-rows", type=int, default=350_000)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--feature-set", default="all", choices=["all", "semantic"])
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train_split = read_split("train")
    test_split = read_split("test")
    train_buildings = train_split["building_id"].tolist()
    test_buildings = test_split["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + test_buildings))
    metadata = pd.read_csv(PROCESSED_DIR / "d_clean_buildings.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    print("Loading electricity...")
    electricity = read_electricity(all_buildings, args.sample_every_hours)
    train_mask = electricity["timestamp"] < pd.Timestamp(args.train_end)
    test_mask = electricity["timestamp"] >= pd.Timestamp(args.test_start)

    print("Building metadata-only frames...")
    train_meta = make_feature_frame(electricity.loc[train_mask], train_buildings, metadata, with_context=False)
    test_meta = make_feature_frame(electricity.loc[test_mask], test_buildings, metadata, with_context=False)
    print("Training LightGBM metadata-only...")
    meta_features, meta_categoricals = select_features(args.feature_set, with_context=False)
    test_meta["prediction"] = fit_predict_lightgbm(
        train_meta,
        test_meta,
        meta_features,
        meta_categoricals,
        args.seed,
        args.max_train_rows,
    )

    print("Building context-lag frames...")
    train_context = make_feature_frame(electricity.loc[train_mask], train_buildings, metadata, with_context=True)
    test_context_source = electricity.loc[test_mask].copy()
    # Context-lag predictions are allowed to use previous observations of the test building at inference time.
    test_context = make_feature_frame(test_context_source, test_buildings, metadata, with_context=True)
    print("Training LightGBM context-lags...")
    context_features, context_categoricals = select_features(args.feature_set, with_context=True)
    test_context["prediction"] = fit_predict_lightgbm(
        train_context,
        test_context,
        context_features,
        context_categoricals,
        args.seed,
        args.max_train_rows,
    )

    print("Computing naive baselines...")
    naive = add_naive_predictions(electricity.loc[test_mask], test_buildings, metadata)

    per_model = [
        per_building_metrics(test_meta, "prediction", "lightgbm_metadata_only", "metadata_only"),
        per_building_metrics(test_context, "prediction", "lightgbm_context_lags", "zero_shot_context"),
        per_building_metrics(naive, "naive_daily", "naive_daily", "zero_shot_context"),
        per_building_metrics(naive, "naive_weekly", "naive_weekly", "zero_shot_context"),
    ]
    per_building = pd.concat(per_model, ignore_index=True)
    summary = summarize_metrics(per_building)

    suffix = f"sample{args.sample_every_hours}h"
    if args.feature_set != "all":
        suffix = f"{suffix}_{args.feature_set}"
    summary.to_csv(TABLES_DIR / f"baseline_lightgbm_regimes_p1_{suffix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_lightgbm_regimes_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Wrote results to {TABLES_DIR}")


if __name__ == "__main__":
    main()
