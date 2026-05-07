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

from features.tabular_features import add_calendar_features, add_static_features, add_weather_features  # noqa: E402


ELECTRICITY_PATH = BDG2_DIR / "data" / "meters" / "cleaned" / "electricity_cleaned.csv"
WEATHER_PATH = BDG2_DIR / "data" / "weather" / "weather.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"


FEATURE_COLS = [
    "target_filled",
    "target_observed",
    "log_sqm",
    "lat",
    "lng",
    "airTemperature",
    "cloudCoverage",
    "dewTemperature",
    "precipDepth1HR",
    "precipDepth6HR",
    "seaLvlPressure",
    "windDirection",
    "windSpeed",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]


class WindowDataset(Dataset):
    def __init__(self, series: dict[str, dict[str, np.ndarray]], indices: list[tuple[str, int]], input_length: int):
        self.series = series
        self.indices = indices
        self.input_length = input_length

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        building_id, target_idx = self.indices[idx]
        item = self.series[building_id]
        start = target_idx - self.input_length
        x = item["features"][start:target_idx]
        y = item["target"][target_idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + self.downsample(x))


class TCNRegressor(nn.Module):
    def __init__(self, n_features: int, channels: int, levels: int, kernel_size: int, dropout: float):
        super().__init__()
        blocks = []
        in_channels = n_features
        for level in range(levels):
            out_channels = channels
            blocks.append(TemporalBlock(in_channels, out_channels, kernel_size, dilation=2**level, dropout=dropout))
            in_channels = out_channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        h = self.tcn(x)[:, :, -1]
        return self.head(h).squeeze(-1)


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS_DIR / f"p1_{name}_buildings.csv")


def read_electricity(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    df = pd.read_csv(ELECTRICITY_PATH, usecols=["timestamp"] + buildings, parse_dates=["timestamp"])
    if sample_every_hours > 1:
        df = df[df["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    return df


def make_long(electricity: pd.DataFrame, buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    df = electricity.melt(id_vars="timestamp", value_vars=buildings, var_name="building_id", value_name="kwh")
    meta_cols = ["building_id", "sqm", "lat", "lng", "site_id"]
    df = df.merge(metadata[meta_cols], on="building_id", how="left")
    df["target"] = np.log1p(df["kwh"].clip(lower=0) / df["sqm"])
    df = df.drop(columns=["kwh"])
    df = add_static_features(df)
    df = add_calendar_features(df)
    df = add_weather_features(df, WEATHER_PATH)
    return df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)


def fit_feature_stats(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    mean = df[FEATURE_COLS].mean(numeric_only=True)
    std = df[FEATURE_COLS].std(numeric_only=True).replace(0, 1.0)
    return mean, std


def frame_to_series(
    df: pd.DataFrame,
    buildings: list[str],
    mean: pd.Series,
    std: pd.Series,
    target_fill_values: dict[str, float],
) -> dict[str, dict[str, np.ndarray]]:
    series = {}
    global_fill = float(np.nanmedian(list(target_fill_values.values())))
    feature_fill = mean.copy()
    for building_id in buildings:
        group = df[df["building_id"] == building_id].copy()
        target = group["target"].to_numpy(dtype="float32")
        observed = np.isfinite(target).astype("float32")
        fill_value = target_fill_values.get(building_id, global_fill)
        group["target_filled"] = np.where(np.isfinite(target), target, fill_value)
        group["target_observed"] = observed
        for col in FEATURE_COLS:
            if col not in group:
                group[col] = np.nan
        features = group[FEATURE_COLS].fillna(feature_fill).astype("float32")
        features = ((features - mean) / std).astype("float32")
        series[building_id] = {
            "timestamps": group["timestamp"].to_numpy(),
            "features": features.to_numpy(dtype="float32"),
            "target": target,
        }
    return series


def build_indices(
    series: dict[str, dict[str, np.ndarray]],
    buildings: list[str],
    input_length: int,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> list[tuple[str, int]]:
    indices = []
    for building_id in buildings:
        item = series[building_id]
        timestamps = pd.to_datetime(item["timestamps"])
        target = item["target"]
        for idx in range(input_length, len(target)):
            ts = timestamps[idx]
            if start is not None and ts < start:
                continue
            if end is not None and ts >= end:
                continue
            if not np.isfinite(target[idx]):
                continue
            indices.append((building_id, idx))
    return indices


def sample_indices(indices: list[tuple[str, int]], max_windows: int, seed: int) -> list[tuple[str, int]]:
    if max_windows <= 0 or len(indices) <= max_windows:
        return indices
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(indices), size=max_windows, replace=False)
    return [indices[i] for i in selected]


def train_model(model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader, args: argparse.Namespace) -> nn.Module:
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()
    best_state = None
    best_valid = float("inf")
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        valid_mae = evaluate_loader(model, valid_loader)
        print(f"epoch={epoch} train_l1={np.mean(train_losses):.6f} valid_l1={valid_mae:.6f}")
        if valid_mae < best_valid:
            best_valid = valid_mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    preds = []
    ys = []
    for x, y in loader:
        preds.append(model(x).detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    if not preds:
        return float("inf")
    pred = np.concatenate(preds)
    true = np.concatenate(ys)
    return float(mean_absolute_error(true, pred))


@torch.no_grad()
def predict_indices(
    model: nn.Module,
    series: dict[str, dict[str, np.ndarray]],
    indices: list[tuple[str, int]],
    input_length: int,
    batch_size: int,
) -> pd.DataFrame:
    dataset = WindowDataset(series, indices, input_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = []
    model.eval()
    for x, _ in loader:
        preds.append(model(x).detach().cpu().numpy())
    pred = np.concatenate(preds) if preds else np.array([])
    rows = []
    for (building_id, idx), yhat in zip(indices, pred):
        rows.append(
            {
                "building_id": building_id,
                "timestamp": pd.Timestamp(series[building_id]["timestamps"][idx]),
                "target": float(series[building_id]["target"][idx]),
                "prediction": float(yhat),
            }
        )
    return pd.DataFrame(rows)


def per_building_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for building_id, group in predictions.groupby("building_id", sort=False):
        rows.append(
            {
                "model": "tcn_global",
                "regime": "zero_shot_context",
                "building_id": building_id,
                "n": len(group),
                "mae": mean_absolute_error(group["target"], group["prediction"]),
                "rmse": math.sqrt(mean_squared_error(group["target"], group["prediction"])),
            }
        )
    return pd.DataFrame(rows)


def summarize(per_building: pd.DataFrame) -> pd.DataFrame:
    return per_building.groupby(["model", "regime"], as_index=False).agg(
        n_buildings=("building_id", "nunique"),
        macro_mae=("mae", "mean"),
        macro_rmse=("rmse", "mean"),
        median_mae=("mae", "median"),
        p90_mae=("mae", lambda s: s.quantile(0.90)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Global TCN baseline for P1 zero-shot context.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every-hours", type=int, default=6)
    parser.add_argument("--input-length", type=int, default=28)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--valid-start", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--max-train-windows", type=int, default=180_000)
    parser.add_argument("--max-valid-windows", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    train_split = read_split("train")
    valid_split = read_split("valid")
    test_split = read_split("test")
    train_buildings = train_split["building_id"].tolist()
    valid_buildings = valid_split["building_id"].tolist()
    test_buildings = test_split["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + valid_buildings + test_buildings))
    metadata = pd.read_csv(PROCESSED_DIR / "d_clean_buildings.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    print("Loading electricity and feature frame...")
    electricity = read_electricity(all_buildings, args.sample_every_hours)
    frame = make_long(electricity, all_buildings, metadata)
    train_end = pd.Timestamp(args.train_end)
    valid_start = pd.Timestamp(args.valid_start)
    test_start = pd.Timestamp(args.test_start)

    train_feature_frame = frame[(frame["building_id"].isin(train_buildings)) & (frame["timestamp"] < train_end)].copy()
    train_feature_frame["target_filled"] = train_feature_frame["target"]
    train_feature_frame["target_observed"] = train_feature_frame["target"].notna().astype("float32")
    train_feature_frame["target_filled"] = train_feature_frame.groupby("building_id")["target_filled"].transform(lambda s: s.fillna(s.median()))
    train_feature_frame["target_filled"] = train_feature_frame["target_filled"].fillna(train_feature_frame["target"].median())
    train_feature_frame = add_static_features(train_feature_frame)
    mean, std = fit_feature_stats(train_feature_frame)

    target_fill_values = (
        train_feature_frame.groupby("building_id")["target"].median().dropna().to_dict()
    )
    global_target_fill = float(train_feature_frame["target"].median())
    for building_id in all_buildings:
        target_fill_values.setdefault(building_id, global_target_fill)

    series = frame_to_series(frame, all_buildings, mean, std, target_fill_values)
    train_indices = build_indices(series, train_buildings, args.input_length, start=None, end=train_end)
    valid_indices = build_indices(series, valid_buildings, args.input_length, start=valid_start, end=test_start)
    test_indices = build_indices(series, test_buildings, args.input_length, start=test_start, end=None)
    train_indices = sample_indices(train_indices, args.max_train_windows, args.seed)
    valid_indices = sample_indices(valid_indices, args.max_valid_windows, args.seed)

    print(f"windows train={len(train_indices)} valid={len(valid_indices)} test={len(test_indices)}")
    train_loader = DataLoader(WindowDataset(series, train_indices, args.input_length), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(WindowDataset(series, valid_indices, args.input_length), batch_size=args.batch_size, shuffle=False)

    model = TCNRegressor(
        n_features=len(FEATURE_COLS),
        channels=args.channels,
        levels=args.levels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    )
    model = train_model(model, train_loader, valid_loader, args)
    predictions = predict_indices(model, series, test_indices, args.input_length, args.batch_size)
    per_building = per_building_metrics(predictions)
    summary = summarize(per_building)

    suffix = f"sample{args.sample_every_hours}h_l{args.input_length}"
    predictions.to_csv(TABLES_DIR / f"predictions_tcn_p1_{suffix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_tcn_p1_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"baseline_tcn_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
