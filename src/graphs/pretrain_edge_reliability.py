from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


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


def make_target_frame(electricity: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    sqm = metadata.set_index("building_id")["sqm"].astype(float)
    out = electricity.copy()
    for building_id in out.columns:
        if building_id == "timestamp":
            continue
        out[building_id] = np.log1p(out[building_id].clip(lower=0) / float(sqm.loc[building_id]))
    return out


def edge_features(edges: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    meta = metadata.set_index("building_id")
    rows = []
    numeric_pairs = [
        ("log_sqm", "size_absdiff"),
        ("yearbuilt", "year_absdiff"),
        ("numberoffloors", "floors_absdiff"),
        ("lat", "lat_absdiff"),
        ("lng", "lng_absdiff"),
        ("climate_airTemperature_mean", "climate_temp_absdiff"),
        ("climate_airTemperature_std", "climate_temp_std_absdiff"),
        ("climate_windSpeed_mean", "climate_wind_absdiff"),
    ]
    for row in edges.itertuples(index=False):
        if row.source not in meta.index or row.target not in meta.index:
            continue
        src = meta.loc[row.source]
        dst = meta.loc[row.target]
        item = {
            "source": row.source,
            "target": row.target,
            "distance": float(row.distance) if pd.notna(row.distance) else 1.0,
            "exp_distance": float(np.exp(-float(row.distance))) if pd.notna(row.distance) else 0.0,
            "same_use": float(src["primaryspaceusage"] == dst["primaryspaceusage"]),
            "same_subuse": float(src["sub_primaryspaceusage"] == dst["sub_primaryspaceusage"]),
            "same_site": float(src["site_id"] == dst["site_id"]),
            "same_timezone": float(src["timezone"] == dst["timezone"]),
        }
        for col, out_col in numeric_pairs:
            a = pd.to_numeric(src.get(col), errors="coerce")
            b = pd.to_numeric(dst.get(col), errors="coerce")
            item[out_col] = abs(float(a) - float(b)) if pd.notna(a) and pd.notna(b) else np.nan
        rows.append(item)
    return pd.DataFrame(rows)


def add_behavior_labels(features: pd.DataFrame, target_wide: pd.DataFrame, train_buildings: set[str]) -> pd.DataFrame:
    values = target_wide.set_index("timestamp")
    rows = []
    for row in features.itertuples(index=False):
        if row.source not in train_buildings or row.target not in train_buildings:
            continue
        if row.source not in values.columns or row.target not in values.columns:
            continue
        pair = values[[row.source, row.target]].dropna()
        if len(pair) < 50:
            continue
        mae = float(np.mean(np.abs(pair[row.source].to_numpy() - pair[row.target].to_numpy())))
        corr = float(pair[row.source].corr(pair[row.target])) if pair[row.source].std() > 0 and pair[row.target].std() > 0 else 0.0
        item = row._asdict()
        item["behavior_mae"] = mae
        item["behavior_corr"] = 0.0 if not np.isfinite(corr) else corr
        rows.append(item)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    scale = max(float(out["behavior_mae"].median()), 1e-6)
    out["edge_reliability"] = np.exp(-out["behavior_mae"] / scale)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain metadata edge reliability from train-train behavioral similarity.")
    parser.add_argument("--graph", default="g_all_nosite")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train_buildings = read_split("train")["building_id"].tolist()
    all_splits = pd.concat([read_split("train"), read_split("valid"), read_split("test")], ignore_index=True)
    all_buildings = all_splits["building_id"].tolist()
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()
    edges = pd.read_csv(GRAPHS_DIR / f"{args.graph}_k{args.k}_edges.csv")
    features = edge_features(edges, metadata)

    electricity = read_electricity(train_buildings, args.sample_every_hours)
    electricity = electricity[electricity["timestamp"] < pd.Timestamp(args.train_end)].copy()
    target_wide = make_target_frame(electricity, metadata)
    labeled = add_behavior_labels(features, target_wide, set(train_buildings))
    feature_cols = [
        col
        for col in features.columns
        if col not in {"source", "target"}
    ]
    train_df = labeled.dropna(subset=["edge_reliability"]).copy()
    fill_values = train_df[feature_cols].median(numeric_only=True)
    x = train_df[feature_cols].fillna(fill_values)
    y = train_df["edge_reliability"]
    x_train, x_valid, y_train, y_valid = train_test_split(x, y, test_size=0.25, random_state=args.seed)
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.04,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=args.seed,
    )
    model.fit(x_train, y_train)
    valid_pred = np.clip(model.predict(x_valid), 0.02, 1.0)
    all_pred = np.clip(model.predict(features[feature_cols].fillna(fill_values)), 0.02, 1.0)
    weights = features[["source", "target"]].copy()
    weights["edge_weight"] = all_pred.astype("float32")
    weights["pretrain_graph"] = args.graph
    weights["k"] = args.k

    summary = pd.DataFrame(
        [
            {
                "graph": args.graph,
                "k": args.k,
                "train_edges_labeled": len(train_df),
                "valid_mae": mean_absolute_error(y_valid, valid_pred),
                "valid_r2": r2_score(y_valid, valid_pred),
                "weight_mean": float(weights["edge_weight"].mean()),
                "weight_median": float(weights["edge_weight"].median()),
                "weight_p10": float(weights["edge_weight"].quantile(0.10)),
                "weight_p90": float(weights["edge_weight"].quantile(0.90)),
            }
        ]
    )
    suffix = f"{args.graph}_k{args.k}_sample{args.sample_every_hours}h_seed{args.seed}"
    labeled.to_csv(TABLES_DIR / f"edge_reliability_labeled_{suffix}.csv", index=False)
    weights.to_csv(TABLES_DIR / f"edge_reliability_weights_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"edge_reliability_pretrain_summary_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
