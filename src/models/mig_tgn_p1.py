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
GRAPHS_DIR = PROJECT_DIR / "data" / "processed" / "graphs"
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


class GraphWindowDataset(Dataset):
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
        node_idx = item["node_idx"]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), torch.tensor(node_idx, dtype=torch.long)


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


class TCNEncoder(nn.Module):
    def __init__(self, n_features: int, channels: int, levels: int, kernel_size: int, dropout: float):
        super().__init__()
        blocks = []
        in_channels = n_features
        for level in range(levels):
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation=2**level, dropout=dropout))
            in_channels = channels
        self.tcn = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return self.tcn(x)[:, :, -1]


class GraphSAGELayer(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.self_lin = nn.Linear(channels, channels)
        self.neigh_lin = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, degree: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, h[src])
        neigh = agg / degree.clamp_min(1.0).unsqueeze(-1)
        out = self.self_lin(h) + self.neigh_lin(neigh)
        return self.dropout(torch.relu(self.norm(out)))


class MIGTGN(nn.Module):
    def __init__(
        self,
        n_temporal_features: int,
        n_node_features: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        degree: torch.Tensor,
        reliability: torch.Tensor,
        temporal_channels: int,
        graph_channels: int,
        temporal_levels: int,
        graph_layers: int,
        kernel_size: int,
        dropout: float,
        reliability_gate: bool,
    ):
        super().__init__()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("degree", degree)
        self.register_buffer("reliability", reliability)
        self.reliability_gate = reliability_gate
        self.temporal = TCNEncoder(n_temporal_features, temporal_channels, temporal_levels, kernel_size, dropout)
        self.node_encoder = nn.Sequential(
            nn.Linear(n_node_features, graph_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(graph_channels, graph_channels),
            nn.ReLU(),
        )
        self.sage = nn.ModuleList([GraphSAGELayer(graph_channels, dropout) for _ in range(graph_layers)])
        self.gate = nn.Sequential(nn.Linear(temporal_channels + graph_channels, graph_channels), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(temporal_channels + graph_channels, temporal_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(temporal_channels, 1),
        )

    def graph_embeddings(self, node_features: torch.Tensor) -> torch.Tensor:
        h = self.node_encoder(node_features)
        for layer in self.sage:
            h = layer(h, self.src, self.dst, self.degree)
        return h

    def forward(self, x: torch.Tensor, node_idx: torch.Tensor, node_features: torch.Tensor) -> torch.Tensor:
        temporal_h = self.temporal(x)
        graph_h_all = self.graph_embeddings(node_features)
        graph_h = graph_h_all[node_idx]
        gate = self.gate(torch.cat([temporal_h, graph_h], dim=-1))
        if self.reliability_gate:
            gate = gate * self.reliability[node_idx].unsqueeze(-1)
        graph_h = gate * graph_h
        return self.head(torch.cat([temporal_h, graph_h], dim=-1)).squeeze(-1)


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
    node_index: dict[str, int],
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
            "node_idx": node_index[building_id],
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


def build_node_features(metadata: pd.DataFrame, train_buildings: set[str]) -> tuple[torch.Tensor, dict[str, int]]:
    metadata = metadata.sort_values("building_id").reset_index(drop=True)
    node_index = {building_id: idx for idx, building_id in enumerate(metadata["building_id"])}
    numeric_cols = ["log_sqm", "yearbuilt", "numberoffloors"]
    for col in numeric_cols:
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")
    train_mask = metadata["building_id"].isin(train_buildings)
    mean = metadata.loc[train_mask, numeric_cols].mean(numeric_only=True)
    std = metadata.loc[train_mask, numeric_cols].std(numeric_only=True).replace(0, 1.0)
    numeric = ((metadata[numeric_cols].fillna(mean) - mean) / std).astype("float32")
    categoricals = pd.get_dummies(
        metadata[["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry"]].fillna("missing").astype(str),
        dummy_na=False,
        dtype="float32",
    )
    node_features = pd.concat([numeric, categoricals], axis=1).astype("float32")
    return torch.tensor(node_features.to_numpy(dtype="float32")), node_index


def load_graph_tensors(graph_name: str, k: int, node_index: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src = []
    dst = []
    if graph_name != "g_self":
        edges = pd.read_csv(GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv")
        for row in edges.itertuples(index=False):
            if row.source not in node_index or row.target not in node_index:
                continue
            i = node_index[row.source]
            j = node_index[row.target]
            src.extend([i, j])
            dst.extend([j, i])
    # Self loops keep isolated nodes usable and stabilize GraphSAGE aggregation.
    for i in range(len(node_index)):
        src.append(i)
        dst.append(i)
    src_t = torch.tensor(src, dtype=torch.long)
    dst_t = torch.tensor(dst, dtype=torch.long)
    degree = torch.zeros(len(node_index), dtype=torch.float32)
    degree.index_add_(0, dst_t, torch.ones_like(dst_t, dtype=torch.float32))
    return src_t, dst_t, degree


def load_reliability(graph_name: str, k: int, metadata: pd.DataFrame, node_index: dict[str, int]) -> torch.Tensor:
    values = np.ones(len(node_index), dtype="float32")
    if graph_name == "g_self":
        return torch.tensor(values)
    edge_path = GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv"
    if not edge_path.exists():
        return torch.tensor(values)
    edges = pd.read_csv(edge_path)
    node_meta = metadata.set_index("building_id")
    rows = []
    for building_id, group in pd.concat(
        [
            edges.rename(columns={"source": "building_id", "target": "neighbor"})[["building_id", "neighbor", "distance"]],
            edges.rename(columns={"target": "building_id", "source": "neighbor"})[["building_id", "neighbor", "distance"]],
        ],
        ignore_index=True,
    ).groupby("building_id"):
        if building_id not in node_index:
            continue
        same_use = []
        same_site = []
        distances = []
        for row in group.itertuples(index=False):
            if row.neighbor not in node_index:
                continue
            same_use.append(node_meta.loc[building_id, "primaryspaceusage"] == node_meta.loc[row.neighbor, "primaryspaceusage"])
            same_site.append(node_meta.loc[building_id, "site_id"] == node_meta.loc[row.neighbor, "site_id"])
            if pd.notna(row.distance):
                distances.append(float(row.distance))
        rows.append(
            {
                "building_id": building_id,
                "same_use": np.mean(same_use) if same_use else 0.0,
                "same_site": np.mean(same_site) if same_site else 0.0,
                "mean_distance": np.mean(distances) if distances else 1.0,
                "degree": len(group),
            }
        )
    rel = pd.DataFrame(rows)
    if rel.empty:
        return torch.tensor(values)
    degree_score = np.log1p(rel["degree"]) / np.log1p(max(rel["degree"].max(), 1))
    distance_score = 1.0 - rel["mean_distance"].clip(0.0, 1.0)
    score = 0.45 * rel["same_use"] + 0.35 * distance_score + 0.20 * degree_score
    # Keep some graph signal even for low-score nodes, but damp unreliable neighborhoods.
    rel["reliability"] = (0.15 + 0.85 * score.clip(0.0, 1.0)).astype("float32")
    for row in rel.itertuples(index=False):
        values[node_index[row.building_id]] = row.reliability
    return torch.tensor(values)


def train_model(
    model: MIGTGN,
    node_features: torch.Tensor,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    args: argparse.Namespace,
) -> MIGTGN:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()
    best_state = None
    best_valid = float("inf")
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, node_idx in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x, node_idx, node_features), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        valid_mae = evaluate_loader(model, node_features, valid_loader)
        print(f"epoch={epoch} train_l1={np.mean(losses):.6f} valid_l1={valid_mae:.6f}")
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
def evaluate_loader(model: MIGTGN, node_features: torch.Tensor, loader: DataLoader) -> float:
    model.eval()
    preds = []
    ys = []
    for x, y, node_idx in loader:
        preds.append(model(x, node_idx, node_features).detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    if not preds:
        return float("inf")
    return float(mean_absolute_error(np.concatenate(ys), np.concatenate(preds)))


@torch.no_grad()
def predict_indices(
    model: MIGTGN,
    node_features: torch.Tensor,
    series: dict[str, dict[str, np.ndarray]],
    indices: list[tuple[str, int]],
    input_length: int,
    batch_size: int,
) -> pd.DataFrame:
    dataset = GraphWindowDataset(series, indices, input_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = []
    model.eval()
    for x, _, node_idx in loader:
        preds.append(model(x, node_idx, node_features).detach().cpu().numpy())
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


def per_building_metrics(predictions: pd.DataFrame, model_name: str, graph_name: str, k: int) -> pd.DataFrame:
    rows = []
    for building_id, group in predictions.groupby("building_id", sort=False):
        rows.append(
            {
                "model": model_name,
                "graph": graph_name,
                "k": k,
                "regime": "zero_shot_context",
                "building_id": building_id,
                "n": len(group),
                "mae": mean_absolute_error(group["target"], group["prediction"]),
                "rmse": math.sqrt(mean_squared_error(group["target"], group["prediction"])),
            }
        )
    return pd.DataFrame(rows)


def add_transfer_metrics(per_building: pd.DataFrame, baseline_path: Path) -> pd.DataFrame:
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
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MIG-TGN v1: TCN + metadata GraphSAGE for P1.")
    parser.add_argument("--graph", default="g_semantic")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every-hours", type=int, default=6)
    parser.add_argument("--input-length", type=int, default=28)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--valid-start", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--max-train-windows", type=int, default=80_000)
    parser.add_argument("--max-valid-windows", type=int, default=16_000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--temporal-channels", type=int, default=48)
    parser.add_argument("--temporal-levels", type=int, default=3)
    parser.add_argument("--graph-channels", type=int, default=32)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--variant", default="graphsage", choices=["metadata_mlp", "graphsage"])
    parser.add_argument("--reliability-gate", action="store_true")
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
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    node_features, node_index = build_node_features(metadata, set(train_buildings))
    graph_for_tensors = "g_self" if args.variant == "metadata_mlp" else args.graph
    src, dst, degree = load_graph_tensors(graph_for_tensors, args.k, node_index)
    reliability = load_reliability(graph_for_tensors, args.k, metadata, node_index)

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
    mean, std = fit_feature_stats(train_feature_frame)

    target_fill_values = train_feature_frame.groupby("building_id")["target"].median().dropna().to_dict()
    global_target_fill = float(train_feature_frame["target"].median())
    for building_id in all_buildings:
        target_fill_values.setdefault(building_id, global_target_fill)

    series = frame_to_series(frame, all_buildings, mean, std, target_fill_values, node_index)
    train_indices = build_indices(series, train_buildings, args.input_length, start=None, end=train_end)
    valid_indices = build_indices(series, valid_buildings, args.input_length, start=valid_start, end=test_start)
    test_indices = build_indices(series, test_buildings, args.input_length, start=test_start, end=None)
    train_indices = sample_indices(train_indices, args.max_train_windows, args.seed)
    valid_indices = sample_indices(valid_indices, args.max_valid_windows, args.seed)
    print(
        f"variant={args.variant} reliability_gate={args.reliability_gate} graph={args.graph}_k{args.k} "
        f"graph_layers={args.graph_layers} windows train={len(train_indices)} "
        f"valid={len(valid_indices)} test={len(test_indices)}"
    )

    train_loader = DataLoader(GraphWindowDataset(series, train_indices, args.input_length), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(GraphWindowDataset(series, valid_indices, args.input_length), batch_size=args.batch_size, shuffle=False)

    model = MIGTGN(
        n_temporal_features=len(FEATURE_COLS),
        n_node_features=node_features.shape[1],
        src=src,
        dst=dst,
        degree=degree,
        reliability=reliability,
        temporal_channels=args.temporal_channels,
        graph_channels=args.graph_channels,
        temporal_levels=args.temporal_levels,
        graph_layers=0 if args.variant == "metadata_mlp" else args.graph_layers,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        reliability_gate=args.reliability_gate,
    )
    model = train_model(model, node_features, train_loader, valid_loader, args)
    predictions = predict_indices(model, node_features, series, test_indices, args.input_length, args.batch_size)
    if args.variant == "metadata_mlp":
        model_name = "tcn_metadata_mlp"
    else:
        model_name = f"mig_tgn_rg_l{args.graph_layers}" if args.reliability_gate else f"mig_tgn_v1_l{args.graph_layers}"
    per_building = per_building_metrics(predictions, model_name, args.graph, args.k)
    baseline_suffix = f"sample{args.sample_every_hours}h_l{args.input_length}"
    baseline_path = TABLES_DIR / f"metrics_by_building_tcn_p1_{baseline_suffix}.csv"
    per_building = add_transfer_metrics(per_building, baseline_path)
    summary = summarize(per_building)

    rg = "rg1" if args.reliability_gate else "rg0"
    suffix = f"{args.variant}_{args.graph}_k{args.k}_gl{args.graph_layers}_{rg}_sample{args.sample_every_hours}h_l{args.input_length}"
    predictions.to_csv(TABLES_DIR / f"predictions_mig_tgn_p1_{suffix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_mig_tgn_p1_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"baseline_mig_tgn_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
