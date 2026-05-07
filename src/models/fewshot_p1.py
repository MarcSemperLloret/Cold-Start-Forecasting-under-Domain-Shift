"""Few-shot calibration evaluation for P1 cold-start.

Trains metadata MLP and/or edge-aware GNN, saves predictions WITH timestamps,
then applies per-building bias calibration using the first N days of each test
building's observed data (N = 0, 1, 7, 30).

Calibration formula per building:
    bias = mean(y_true - y_pred) over first N days of test period
    y_pred_calibrated[t > few_shot_end] = y_pred[t] + bias

This shows whether the graph model benefits more or less from small amounts
of local history than the metadata-only MLP.

Usage:
    python src/models/fewshot_p1.py
    python src/models/fewshot_p1.py --variants mlp gnn --seeds 42 7 123

Output:
    results/tables/fewshot_curve_p1.csv        -- macro MAE by variant x seed x n_days
    results/tables/fewshot_by_building_p1.csv  -- per-building calibrated MAE
"""
from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.metadata_graph_p1 import (  # noqa: E402
    EXOG_COLS,
    PROCESSED_DIR,
    TABLES_DIR,
    MetadataGraphRegressor,
    RowDataset,
    build_node_features,
    fit_exog_stats,
    frame_to_arrays,
    load_graph_tensors,
    load_reliability,
    make_frame,
    read_electricity,
    read_split,
    sample_frame,
    train_model,
)

TEST_START = pd.Timestamp("2017-01-01")
FEWSHOT_DAYS = [0, 1, 3, 7, 30]

VARIANT_CONFIGS: dict[str, dict] = {
    "mlp": dict(
        variant="metadata_mlp",
        graph="g_self",
        k=5,
        hidden=64,
        graph_layers=0,
        dropout=0.10,
        reliability_gate=False,
        edge_aware=False,
        train_neighbor_only=False,
        distance_weighted=False,
        tau=0.20,
        node_feature_set="semantic",
    ),
    "gnn": dict(
        variant="graphsage",
        graph="g_all_nosite",
        k=10,
        hidden=128,
        graph_layers=2,
        dropout=0.20,
        reliability_gate=False,
        edge_aware=True,
        train_neighbor_only=True,
        distance_weighted=True,
        tau=0.20,
        node_feature_set="semantic",
    ),
}


def train_and_predict(
    cfg: dict,
    seed: int,
    split_prefix: str = "p1",
    sample_every_hours: int = 12,
    train_end: str = "2016-11-01",
    valid_start: str = "2016-11-01",
    test_start: str = "2017-01-01",
    max_train_rows: int = 240_000,
    max_valid_rows: int = 60_000,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> pd.DataFrame:
    """Train model and return test predictions with timestamps."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_split = read_split("train", split_prefix)
    valid_split = read_split("valid", split_prefix)
    test_split = read_split("test", split_prefix)
    train_buildings = train_split["building_id"].tolist()
    valid_buildings = valid_split["building_id"].tolist()
    test_buildings = test_split["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + valid_buildings + test_buildings))

    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    node_features, node_index = build_node_features(
        metadata, set(train_buildings), cfg["node_feature_set"], None
    )
    graph_name = "g_self" if cfg["variant"] == "metadata_mlp" else cfg["graph"]
    src, dst, degree, edge_weight, edge_attr = load_graph_tensors(
        graph_name, cfg["k"], node_index, set(train_buildings),
        cfg["train_neighbor_only"], cfg["distance_weighted"], cfg["tau"],
        metadata, None,
    )
    reliability = load_reliability(graph_name, cfg["k"], metadata, node_index)

    from models.metadata_graph_p1 import ELECTRICITY_PATH  # noqa: PLC0415
    electricity = read_electricity(all_buildings, sample_every_hours)
    frame = make_frame(electricity, all_buildings, metadata)

    train_end_ts = pd.Timestamp(train_end)
    valid_start_ts = pd.Timestamp(valid_start)
    test_start_ts = pd.Timestamp(test_start)

    train_df = frame[(frame["building_id"].isin(train_buildings)) & (frame["timestamp"] < train_end_ts)].copy()
    valid_df = frame[
        (frame["building_id"].isin(valid_buildings))
        & (frame["timestamp"] >= valid_start_ts)
        & (frame["timestamp"] < test_start_ts)
    ].copy()
    test_df = frame[(frame["building_id"].isin(test_buildings)) & (frame["timestamp"] >= test_start_ts)].copy()

    mean, std = fit_exog_stats(train_df)
    train_sampled = sample_frame(train_df, max_train_rows, seed)
    valid_sampled = sample_frame(valid_df, max_valid_rows, seed)

    train_exog, train_nidx, train_y, _ = frame_to_arrays(train_sampled, node_index, mean, std)
    valid_exog, valid_nidx, valid_y, _ = frame_to_arrays(valid_sampled, node_index, mean, std)
    test_exog, test_nidx, test_y, test_bids = frame_to_arrays(test_df, node_index, mean, std)
    test_timestamps = test_df["timestamp"].to_numpy()

    _args = types.SimpleNamespace(epochs=epochs, patience=patience, lr=lr, weight_decay=weight_decay)
    train_loader = DataLoader(RowDataset(train_exog, train_nidx, train_y), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(RowDataset(valid_exog, valid_nidx, valid_y), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(RowDataset(test_exog, test_nidx, test_y), batch_size=batch_size, shuffle=False)

    model = MetadataGraphRegressor(
        n_exog_features=len(EXOG_COLS),
        n_node_features=node_features.shape[1],
        src=src, dst=dst, degree=degree, edge_weight=edge_weight, edge_attr=edge_attr,
        reliability=reliability,
        hidden=cfg["hidden"],
        graph_layers=cfg["graph_layers"],
        dropout=cfg["dropout"],
        reliability_gate=cfg["reliability_gate"],
        edge_aware=cfg["edge_aware"],
    )
    model = train_model(model, node_features, train_loader, valid_loader, _args)

    model.eval()
    preds = []
    with torch.no_grad():
        for exog, nidx, _ in test_loader:
            preds.append(model(exog, nidx, node_features).cpu().numpy())

    return pd.DataFrame(
        {
            "building_id": test_bids,
            "timestamp": test_timestamps,
            "target": test_y,
            "prediction": np.concatenate(preds),
        }
    )


def apply_calibration(df: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Return subset of predictions (after calibration window) with bias correction."""
    if n_days == 0:
        result = df.copy()
        result["n_days"] = 0
        result["calibrated_prediction"] = result["prediction"]
        return result

    calib_end = TEST_START + pd.Timedelta(days=n_days)
    parts = []
    for bid, grp in df.groupby("building_id", sort=False):
        calib = grp[grp["timestamp"] < calib_end]
        eval_part = grp[grp["timestamp"] >= calib_end].copy()
        if len(calib) == 0 or len(eval_part) == 0:
            continue
        bias = (calib["target"] - calib["prediction"]).mean()
        eval_part["calibrated_prediction"] = eval_part["prediction"] + bias
        eval_part["n_days"] = n_days
        parts.append(eval_part)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def per_building_metrics(df: pd.DataFrame, variant: str, seed: int) -> pd.DataFrame:
    rows = []
    for (bid, n_days), grp in df.groupby(["building_id", "n_days"], sort=False):
        valid = grp.dropna(subset=["target", "calibrated_prediction"])
        if len(valid) < 5:
            continue
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "building_id": bid,
                "n_days": int(n_days),
                "n": len(valid),
                "mae": mean_absolute_error(valid["target"], valid["calibrated_prediction"]),
                "rmse": math.sqrt(mean_squared_error(valid["target"], valid["calibrated_prediction"])),
            }
        )
    return pd.DataFrame(rows)


def _pred_cache_path(variant: str, seed: int, pfx: str) -> Path:
    return TABLES_DIR / f"fewshot_preds_cache_{variant}_seed{seed}_{pfx}.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["mlp", "gnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument("--fewshot-days", nargs="+", type=int, default=FEWSHOT_DAYS)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--split-prefix", default="p1")
    parser.add_argument(
        "--use-cached", action="store_true",
        help="Load cached raw predictions instead of retraining. "
             "Only computes calibration for days not yet in the curve CSV.",
    )
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pfx = args.split_prefix
    curve_path = TABLES_DIR / f"fewshot_curve_{pfx}.csv"
    bybuilding_path = TABLES_DIR / f"fewshot_by_building_{pfx}.csv"

    # Load existing results when using cached mode so we can append new days
    existing_curve = pd.read_csv(curve_path) if (args.use_cached and curve_path.exists()) else pd.DataFrame()
    existing_bybuilding = pd.read_csv(bybuilding_path) if (args.use_cached and bybuilding_path.exists()) else pd.DataFrame()

    all_by_building: list[pd.DataFrame] = []
    all_curves: list[dict] = []

    for variant in args.variants:
        cfg = VARIANT_CONFIGS[variant]
        for seed in args.seeds:
            # Determine which days still need computing
            days_todo = list(args.fewshot_days)
            if not existing_curve.empty:
                done = set(
                    existing_curve[
                        (existing_curve["variant"] == variant) & (existing_curve["seed"] == seed)
                    ]["n_days"].tolist()
                )
                days_todo = [d for d in days_todo if d not in done]
                if not days_todo:
                    print(f"\n=== Variant: {variant}  Seed: {seed} — all days cached, skipping ===")
                    continue

            print(f"\n=== Variant: {variant}  Seed: {seed}  days_todo={days_todo} ===")

            cache_path = _pred_cache_path(variant, seed, pfx)
            if args.use_cached and cache_path.exists():
                print(f"  Loading cached predictions from {cache_path.name}")
                preds = pd.read_csv(cache_path, parse_dates=["timestamp"])
            else:
                preds = train_and_predict(
                    cfg, seed,
                    split_prefix=pfx,
                    sample_every_hours=args.sample_every_hours,
                    epochs=args.epochs,
                    patience=args.patience,
                )
                preds.to_csv(cache_path, index=False)
                print(f"  Cached predictions to {cache_path.name}")

            for n_days in days_todo:
                cal = apply_calibration(preds, n_days)
                if cal.empty:
                    print(f"  n_days={n_days}: no eval data")
                    continue
                pb = per_building_metrics(cal, variant, seed)
                if pb.empty:
                    continue
                all_by_building.append(pb)
                all_curves.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "n_days": n_days,
                        "n_buildings": int(pb["building_id"].nunique()),
                        "macro_mae": float(pb["mae"].mean()),
                        "median_mae": float(pb["mae"].median()),
                        "p90_mae": float(pb["mae"].quantile(0.90)),
                    }
                )
                print(
                    f"  n_days={n_days:2d}: macro_mae={pb['mae'].mean():.6f}  "
                    f"n_buildings={pb['building_id'].nunique()}"
                )

    # Merge new results with existing ones
    new_curve_df = pd.DataFrame(all_curves)
    curve_df = pd.concat([existing_curve, new_curve_df], ignore_index=True) if not new_curve_df.empty else existing_curve
    if not curve_df.empty:
        curve_df = curve_df.sort_values(["variant", "seed", "n_days"]).reset_index(drop=True)
        curve_df.to_csv(curve_path, index=False)
        print("\n=== Few-shot curve summary ===")
        print(curve_df.to_string(index=False))

    new_bybuilding = pd.concat(all_by_building, ignore_index=True) if all_by_building else pd.DataFrame()
    bybuilding_df = pd.concat([existing_bybuilding, new_bybuilding], ignore_index=True) if not new_bybuilding.empty else existing_bybuilding
    if not bybuilding_df.empty:
        bybuilding_df.to_csv(bybuilding_path, index=False)

    print(f"\nWrote results to {TABLES_DIR}")


if __name__ == "__main__":
    main()
