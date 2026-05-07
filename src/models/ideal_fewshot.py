from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.tabular_features import add_calendar_features  # noqa: E402


PROCESSED_DIR = PROJECT_DIR / "data" / "processed_ideal"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"

FEWSHOT_DAYS = [0, 1, 7, 30]
CALENDAR_COLS = ["is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
NUMERIC_META_COLS = [
    "residents",
    "urban_rural_class",
    "yearbuilt",
    "new_build_year",
    "occupied_days",
    "occupied_nights",
    "numberoffloors",
    "missing_ratio",
]
CATEGORICAL_META_COLS = [
    "site_id",
    "install_type",
    "study_class",
    "hometype",
    "income_band",
    "equivalised_income",
    "occupancy",
    "urban_rural_name",
    "build_era",
    "smart_monitors",
    "smart_automation",
    "entry_floor",
    "outdoor_space",
    "outdoor_drying",
]


class RowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype("float32")
        self.y = y.astype("float32")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx], dtype=torch.float32)


class MLPRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def read_split(name: str, prefix: str) -> list[str]:
    return pd.read_csv(SPLITS_DIR / f"{prefix}_{name}_buildings.csv")["building_id"].tolist()


def make_frame(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    usecols = ["timestamp"] + buildings
    consumption = pd.read_csv(PROCESSED_DIR / "consumption_hourly.csv", usecols=usecols, parse_dates=["timestamp"])
    if sample_every_hours > 1:
        consumption = consumption[consumption["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    df = consumption.melt(id_vars="timestamp", value_vars=buildings, var_name="building_id", value_name="watts")
    df["watts"] = pd.to_numeric(df["watts"], errors="coerce")
    df = df.dropna(subset=["watts"])
    df = df[df["watts"].ge(0)].copy()
    df["target"] = np.log1p(df["watts"])
    df = add_calendar_features(df)
    return df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)


def build_metadata_features(metadata: pd.DataFrame, train_buildings: set[str]) -> tuple[pd.DataFrame, list[str]]:
    meta = metadata.copy()
    for col in NUMERIC_META_COLS:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    train_mask = meta["building_id"].isin(train_buildings)
    mean = meta.loc[train_mask, NUMERIC_META_COLS].mean(numeric_only=True)
    std = meta.loc[train_mask, NUMERIC_META_COLS].std(numeric_only=True).replace(0, 1.0)
    numeric = ((meta[NUMERIC_META_COLS].fillna(mean) - mean) / std).astype("float32")
    categorical = pd.get_dummies(meta[CATEGORICAL_META_COLS].fillna("missing").astype(str), dtype="float32")
    features = pd.concat([meta[["building_id"]].reset_index(drop=True), numeric.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)
    feature_cols = [col for col in features.columns if col != "building_id"]
    return features, feature_cols


def attach_features(frame: pd.DataFrame, meta_features: pd.DataFrame) -> pd.DataFrame:
    return frame.merge(meta_features, on="building_id", how="left")


def fit_feature_stats(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.Series, pd.Series]:
    mean = df[feature_cols].mean(numeric_only=True)
    std = df[feature_cols].std(numeric_only=True).replace(0, 1.0)
    return mean, std


def frame_to_arrays(df: pd.DataFrame, feature_cols: list[str], mean: pd.Series, std: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = df[feature_cols].fillna(mean)
    x = ((x - mean) / std).astype("float32").to_numpy(dtype="float32")
    y = df["target"].to_numpy(dtype="float32")
    return x, y


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
) -> nn.Module:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.L1Loss()
    best_state = None
    best_valid = float("inf")
    patience_left = patience
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        valid_mae = evaluate(model, valid_loader)
        print(f"epoch={epoch} train_l1={np.mean(losses):.5f} valid_l1={valid_mae:.5f}")
        if valid_mae < best_valid:
            best_valid = valid_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    preds = []
    ys = []
    for x, y in loader:
        preds.append(model(x).detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    return float(mean_absolute_error(np.concatenate(ys), np.concatenate(preds))) if preds else float("inf")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    preds = []
    for x, _ in loader:
        preds.append(model(x).detach().cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


def apply_calibration(preds: pd.DataFrame, n_days: int) -> pd.DataFrame:
    parts = []
    for _, grp in preds.groupby("building_id", sort=False):
        start = grp["timestamp"].min()
        if n_days == 0:
            out = grp.copy()
            out["calibrated_prediction"] = out["prediction"]
            out["n_days"] = 0
            parts.append(out)
            continue
        calib_end = start + pd.Timedelta(days=n_days)
        calib = grp[grp["timestamp"] < calib_end]
        eval_part = grp[grp["timestamp"] >= calib_end].copy()
        if len(calib) == 0 or len(eval_part) < 24:
            continue
        bias = (calib["target"] - calib["prediction"]).mean()
        eval_part["calibrated_prediction"] = eval_part["prediction"] + bias
        eval_part["n_days"] = n_days
        parts.append(eval_part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def per_home_metrics(df: pd.DataFrame, seed: int, n_days: int) -> pd.DataFrame:
    rows = []
    for bid, grp in df.groupby("building_id", sort=False):
        rows.append(
            {
                "dataset": "IDEAL",
                "variant": "mlp",
                "seed": seed,
                "building_id": bid,
                "n_days": n_days,
                "n": len(grp),
                "mae": mean_absolute_error(grp["target"], grp["calibrated_prediction"]),
                "rmse": math.sqrt(mean_squared_error(grp["target"], grp["calibrated_prediction"])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-prefix", default="ideal_p1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument("--fewshot-days", nargs="+", type=int, default=FEWSHOT_DAYS)
    parser.add_argument("--sample-every-hours", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-train-rows", type=int, default=300_000)
    parser.add_argument("--max-valid-rows", type=int, default=80_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    by_home = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        train_ids = read_split("train", args.split_prefix)
        valid_ids = read_split("valid", args.split_prefix)
        test_ids = read_split("test", args.split_prefix)
        all_ids = sorted(set(train_ids + valid_ids + test_ids))

        metadata = pd.read_csv(PROCESSED_DIR / "metadata.csv")
        metadata = metadata[metadata["building_id"].isin(all_ids)].copy()
        meta_features, meta_feature_cols = build_metadata_features(metadata, set(train_ids))
        feature_cols = CALENDAR_COLS + meta_feature_cols

        frame = attach_features(make_frame(all_ids, args.sample_every_hours), meta_features)
        train_df = frame[frame["building_id"].isin(train_ids)].copy()
        valid_df = frame[frame["building_id"].isin(valid_ids)].copy()
        test_df = frame[frame["building_id"].isin(test_ids)].copy()

        mean, std = fit_feature_stats(train_df, feature_cols)
        train_sample = train_df.sample(n=min(len(train_df), args.max_train_rows), random_state=seed)
        valid_sample = valid_df.sample(n=min(len(valid_df), args.max_valid_rows), random_state=seed)
        train_x, train_y = frame_to_arrays(train_sample, feature_cols, mean, std)
        valid_x, valid_y = frame_to_arrays(valid_sample, feature_cols, mean, std)
        test_x, test_y = frame_to_arrays(test_df, feature_cols, mean, std)

        train_loader = DataLoader(RowDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
        valid_loader = DataLoader(RowDataset(valid_x, valid_y), batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(RowDataset(test_x, test_y), batch_size=args.batch_size, shuffle=False)

        print(f"\n=== IDEAL MLP seed={seed} train_rows={len(train_sample)} valid_rows={len(valid_sample)} test_rows={len(test_df)} ===")
        model = MLPRegressor(n_features=len(feature_cols), hidden=args.hidden, dropout=args.dropout)
        model = train_model(model, train_loader, valid_loader, args.epochs, args.patience, args.lr, args.weight_decay)
        pred_df = test_df[["building_id", "timestamp"]].copy()
        pred_df["target"] = test_y
        pred_df["prediction"] = predict(model, test_loader)
        pred_df.to_csv(TABLES_DIR / f"ideal_preds_cache_mlp_seed{seed}.csv", index=False)

        for n_days in args.fewshot_days:
            cal = apply_calibration(pred_df, n_days)
            if cal.empty:
                continue
            pb = per_home_metrics(cal, seed, n_days)
            by_home.append(pb)
            curve_rows.append(
                {
                    "dataset": "IDEAL",
                    "variant": "mlp",
                    "seed": seed,
                    "n_days": n_days,
                    "n_buildings": int(pb["building_id"].nunique()),
                    "macro_mae": float(pb["mae"].mean()),
                    "median_mae": float(pb["mae"].median()),
                    "p90_mae": float(pb["mae"].quantile(0.90)),
                }
            )
            print(f"  n_days={n_days:2d}: macro_mae={pb['mae'].mean():.5f} n_homes={pb['building_id'].nunique()}")

    curve = pd.DataFrame(curve_rows).sort_values(["seed", "n_days"])
    by_home_df = pd.concat(by_home, ignore_index=True) if by_home else pd.DataFrame()
    curve.to_csv(TABLES_DIR / "ideal_fewshot_curve.csv", index=False)
    by_home_df.to_csv(TABLES_DIR / "ideal_fewshot_by_home.csv", index=False)
    print("\n=== IDEAL few-shot summary ===")
    if not curve.empty:
        print(curve.groupby("n_days").agg(macro_mae_mean=("macro_mae", "mean"), macro_mae_std=("macro_mae", "std"), n_seeds=("seed", "nunique")).reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
