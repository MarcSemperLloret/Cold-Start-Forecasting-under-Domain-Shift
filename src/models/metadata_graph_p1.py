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

EXOG_COLS = [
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


class RowDataset(Dataset):
    def __init__(self, exog: np.ndarray, node_idx: np.ndarray, target: np.ndarray):
        self.exog = exog
        self.node_idx = node_idx
        self.target = target

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.exog[idx]),
            torch.tensor(self.node_idx[idx], dtype=torch.long),
            torch.tensor(self.target[idx], dtype=torch.float32),
        )


class GraphSAGELayer(nn.Module):
    def __init__(self, channels: int, edge_dim: int, dropout: float, edge_aware: bool):
        super().__init__()
        self.edge_aware = edge_aware
        self.self_lin = nn.Linear(channels, channels)
        self.neigh_lin = nn.Linear(channels, channels)
        if edge_aware:
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, channels),
                nn.ReLU(),
                nn.Linear(channels, channels),
                nn.Sigmoid(),
            )
            self.att_mlp = nn.Sequential(
                nn.Linear(channels * 2 + edge_dim, channels),
                nn.ReLU(),
                nn.Linear(channels, 1),
                nn.Sigmoid(),
            )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        degree: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        messages = h[src] * edge_weight.unsqueeze(-1)
        effective_weight = edge_weight
        if self.edge_aware:
            edge_gate = self.edge_mlp(edge_attr)
            att = self.att_mlp(torch.cat([h[src], h[dst], edge_attr], dim=-1)).squeeze(-1)
            messages = messages * edge_gate * att.unsqueeze(-1)
            effective_weight = edge_weight * att
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        denom = torch.zeros_like(degree)
        denom.index_add_(0, dst, effective_weight)
        neigh = agg / denom.clamp_min(1e-6).unsqueeze(-1)
        out = self.self_lin(h) + self.neigh_lin(neigh)
        return self.dropout(torch.relu(self.norm(out)))


class GATLayer(nn.Module):
    def __init__(self, channels: int, edge_dim: int, dropout: float, edge_aware: bool):
        super().__init__()
        self.edge_aware = edge_aware
        self.node_lin = nn.Linear(channels, channels, bias=False)
        self.self_lin = nn.Linear(channels, channels)
        self.att_lin = nn.Linear(channels * 2 + edge_dim, 1)
        if edge_aware:
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, channels),
                nn.ReLU(),
                nn.Linear(channels, channels),
                nn.Sigmoid(),
            )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        degree: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        z = self.node_lin(h)
        logits = self.leaky_relu(self.att_lin(torch.cat([z[src], z[dst], edge_attr], dim=-1)).squeeze(-1))
        max_per_dst = torch.full((h.shape[0],), -torch.inf, dtype=logits.dtype, device=logits.device)
        max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_per_dst[dst]) * edge_weight
        denom = torch.zeros_like(degree)
        denom.index_add_(0, dst, exp_logits)
        alpha = exp_logits / denom[dst].clamp_min(1e-6)
        messages = z[src] * alpha.unsqueeze(-1)
        if self.edge_aware:
            messages = messages * self.edge_mlp(edge_attr)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        out = self.self_lin(h) + agg
        return self.dropout(torch.relu(self.norm(out)))


class GINLayer(nn.Module):
    def __init__(self, channels: int, edge_dim: int, dropout: float, edge_aware: bool):
        super().__init__()
        self.edge_aware = edge_aware
        self.eps = nn.Parameter(torch.zeros(1))
        if edge_aware:
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, channels),
                nn.ReLU(),
                nn.Linear(channels, channels),
                nn.Sigmoid(),
            )
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        degree: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        messages = h[src] * edge_weight.unsqueeze(-1)
        if self.edge_aware:
            messages = messages * self.edge_mlp(edge_attr)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        out = self.mlp((1.0 + self.eps) * h + agg)
        return self.dropout(torch.relu(self.norm(out)))


class MetadataGraphRegressor(nn.Module):
    def __init__(
        self,
        n_exog_features: int,
        n_node_features: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        degree: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_attr: torch.Tensor,
        reliability: torch.Tensor,
        hidden: int,
        graph_layers: int,
        dropout: float,
        reliability_gate: bool,
        edge_aware: bool,
        gnn_arch: str,
    ):
        super().__init__()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("degree", degree)
        self.register_buffer("edge_weight", edge_weight)
        self.register_buffer("edge_attr", edge_attr)
        self.register_buffer("reliability", reliability)
        self.reliability_gate = reliability_gate
        self.exog_encoder = nn.Sequential(
            nn.Linear(n_exog_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.node_encoder = nn.Sequential(
            nn.Linear(n_node_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        layer_cls = {
            "sage": GraphSAGELayer,
            "gat": GATLayer,
            "gin": GINLayer,
        }[gnn_arch]
        self.sage = nn.ModuleList([layer_cls(hidden, edge_attr.shape[1], dropout, edge_aware) for _ in range(graph_layers)])
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def node_embeddings(self, node_features: torch.Tensor) -> torch.Tensor:
        h0 = self.node_encoder(node_features)
        h = h0
        for layer in self.sage:
            h = layer(h, self.src, self.dst, self.degree, self.edge_weight, self.edge_attr)
        if self.sage:
            gate = self.gate(torch.cat([h0, h], dim=-1))
            if self.reliability_gate:
                gate = gate * self.reliability.unsqueeze(-1)
            h = h0 + gate * h
        return h

    def forward(self, exog: torch.Tensor, node_idx: torch.Tensor, node_features: torch.Tensor) -> torch.Tensor:
        exog_h = self.exog_encoder(exog)
        node_h = self.node_embeddings(node_features)[node_idx]
        return self.head(torch.cat([exog_h, node_h], dim=-1)).squeeze(-1)


def read_split(name: str, prefix: str = "p1") -> pd.DataFrame:
    return pd.read_csv(SPLITS_DIR / f"{prefix}_{name}_buildings.csv")


def read_electricity(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    df = pd.read_csv(ELECTRICITY_PATH, usecols=["timestamp"] + buildings, parse_dates=["timestamp"])
    if sample_every_hours > 1:
        df = df[df["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    return df


def make_frame(electricity: pd.DataFrame, buildings: list[str], metadata: pd.DataFrame) -> pd.DataFrame:
    df = electricity.melt(id_vars="timestamp", value_vars=buildings, var_name="building_id", value_name="kwh")
    df = df.dropna(subset=["kwh"])
    meta_cols = ["building_id", "sqm", "site_id"]
    df = df.merge(metadata[meta_cols], on="building_id", how="left")
    df = df[(df["sqm"].notna()) & (df["sqm"] > 0)].copy()
    df["target"] = np.log1p(df["kwh"].clip(lower=0) / df["sqm"])
    df = add_static_features(df)
    df = add_calendar_features(df)
    df = add_weather_features(df, WEATHER_PATH)
    return df.drop(columns=["kwh"]).sort_values(["building_id", "timestamp"]).reset_index(drop=True)


def build_node_features(
    metadata: pd.DataFrame,
    train_buildings: set[str],
    feature_set: str,
    node_embedding_file: str | None,
) -> tuple[torch.Tensor, dict[str, int]]:
    metadata = metadata.sort_values("building_id").reset_index(drop=True)
    node_index = {building_id: idx for idx, building_id in enumerate(metadata["building_id"])}
    numeric_cols = ["log_sqm", "yearbuilt", "numberoffloors"]
    categorical_cols = ["primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry"]
    if feature_set == "all":
        numeric_cols += ["lat", "lng"]
        categorical_cols = ["site_id"] + categorical_cols
    for col in numeric_cols:
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")
    train_mask = metadata["building_id"].isin(train_buildings)
    mean = metadata.loc[train_mask, numeric_cols].mean(numeric_only=True)
    std = metadata.loc[train_mask, numeric_cols].std(numeric_only=True).replace(0, 1.0)
    numeric = ((metadata[numeric_cols].fillna(mean) - mean) / std).astype("float32")
    categoricals = pd.get_dummies(metadata[categorical_cols].fillna("missing").astype(str), dtype="float32")
    features = pd.concat([numeric, categoricals], axis=1).astype("float32")
    if node_embedding_file:
        emb_path = TABLES_DIR / node_embedding_file if not Path(node_embedding_file).is_absolute() else Path(node_embedding_file)
        embeddings = pd.read_csv(emb_path)
        emb_cols = [col for col in embeddings.columns if col != "building_id"]
        features = pd.concat(
            [
                features.reset_index(drop=True),
                metadata[["building_id"]].merge(embeddings, on="building_id", how="left")[emb_cols].fillna(0.0).astype("float32"),
            ],
            axis=1,
        )
    return torch.tensor(features.to_numpy(dtype="float32")), node_index


def load_graph_tensors(
    graph_name: str,
    k: int,
    node_index: dict[str, int],
    train_buildings: set[str],
    train_neighbor_only: bool,
    distance_weighted: bool,
    tau: float,
    metadata: pd.DataFrame,
    edge_weight_path: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src = []
    dst = []
    weights = []
    attrs = []
    node_meta = metadata.set_index("building_id")
    pretrained_weights = {}
    if edge_weight_path:
        weight_df = pd.read_csv(TABLES_DIR / edge_weight_path if not Path(edge_weight_path).is_absolute() else edge_weight_path)
        for row in weight_df.itertuples(index=False):
            pretrained_weights[(row.source, row.target)] = float(row.edge_weight)

    def add_edge(source: str, target: str, distance: float | None) -> None:
        if source not in node_index or target not in node_index:
            return
        if train_neighbor_only and source not in train_buildings:
            return
        distance_value = 0.0 if distance is None or not np.isfinite(distance) else max(float(distance), 0.0)
        src.append(node_index[source])
        dst.append(node_index[target])
        if distance_weighted:
            base_weight = float(np.exp(-distance_value / max(tau, 1e-6)))
        else:
            base_weight = 1.0
        pretrained = pretrained_weights.get((source, target), pretrained_weights.get((target, source), 1.0))
        weights.append(base_weight * pretrained)
        same_use = float(node_meta.loc[source, "primaryspaceusage"] == node_meta.loc[target, "primaryspaceusage"])
        same_site = float(node_meta.loc[source, "site_id"] == node_meta.loc[target, "site_id"])
        src_log_sqm = float(node_meta.loc[source, "log_sqm"]) if pd.notna(node_meta.loc[source, "log_sqm"]) else 0.0
        dst_log_sqm = float(node_meta.loc[target, "log_sqm"]) if pd.notna(node_meta.loc[target, "log_sqm"]) else 0.0
        size_distance = abs(src_log_sqm - dst_log_sqm)
        attrs.append([distance_value, float(np.exp(-distance_value)), same_use, same_site, size_distance, 0.0])

    if graph_name != "g_self":
        edges = pd.read_csv(GRAPHS_DIR / f"{graph_name}_k{k}_edges.csv")
        for row in edges.itertuples(index=False):
            distance = float(row.distance) if pd.notna(row.distance) else None
            add_edge(row.source, row.target, distance)
            add_edge(row.target, row.source, distance)
    for i in range(len(node_index)):
        src.append(i)
        dst.append(i)
        weights.append(1.0)
        attrs.append([0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    src_t = torch.tensor(src, dtype=torch.long)
    dst_t = torch.tensor(dst, dtype=torch.long)
    weight_t = torch.tensor(weights, dtype=torch.float32)
    attr_t = torch.tensor(attrs, dtype=torch.float32)
    degree = torch.zeros(len(node_index), dtype=torch.float32)
    degree.index_add_(0, dst_t, weight_t)
    return src_t, dst_t, degree, weight_t, attr_t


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
    both = pd.concat(
        [
            edges.rename(columns={"source": "building_id", "target": "neighbor"})[["building_id", "neighbor", "distance"]],
            edges.rename(columns={"target": "building_id", "source": "neighbor"})[["building_id", "neighbor", "distance"]],
        ],
        ignore_index=True,
    )
    for building_id, group in both.groupby("building_id"):
        if building_id not in node_index:
            continue
        same_use = []
        distances = []
        for row in group.itertuples(index=False):
            if row.neighbor not in node_index:
                continue
            same_use.append(node_meta.loc[building_id, "primaryspaceusage"] == node_meta.loc[row.neighbor, "primaryspaceusage"])
            if pd.notna(row.distance):
                distances.append(float(row.distance))
        rows.append(
            {
                "building_id": building_id,
                "same_use": np.mean(same_use) if same_use else 0.0,
                "mean_distance": np.mean(distances) if distances else 1.0,
                "degree": len(group),
            }
        )
    rel = pd.DataFrame(rows)
    if rel.empty:
        return torch.tensor(values)
    degree_score = np.log1p(rel["degree"]) / np.log1p(max(rel["degree"].max(), 1))
    distance_score = 1.0 - rel["mean_distance"].clip(0.0, 1.0)
    score = 0.50 * rel["same_use"] + 0.35 * distance_score + 0.15 * degree_score
    rel["reliability"] = (0.10 + 0.90 * score.clip(0.0, 1.0)).astype("float32")
    for row in rel.itertuples(index=False):
        values[node_index[row.building_id]] = row.reliability
    return torch.tensor(values)


def fit_exog_stats(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    mean = df[EXOG_COLS].mean(numeric_only=True)
    std = df[EXOG_COLS].std(numeric_only=True).replace(0, 1.0)
    return mean, std


def frame_to_arrays(df: pd.DataFrame, node_index: dict[str, int], mean: pd.Series, std: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    exog = df[EXOG_COLS].fillna(mean).astype("float32")
    exog = ((exog - mean) / std).astype("float32").to_numpy(dtype="float32")
    node_idx = df["building_id"].map(node_index).to_numpy(dtype="int64")
    target = df["target"].to_numpy(dtype="float32")
    return exog, node_idx, target, df["building_id"].to_numpy()


def sample_frame(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=seed)


def train_model(
    model: MetadataGraphRegressor,
    node_features: torch.Tensor,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    args: argparse.Namespace,
) -> MetadataGraphRegressor:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()
    best_state = None
    best_valid = float("inf")
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for exog, node_idx, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(exog, node_idx, node_features), y)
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
def evaluate_loader(model: MetadataGraphRegressor, node_features: torch.Tensor, loader: DataLoader) -> float:
    model.eval()
    preds = []
    ys = []
    for exog, node_idx, y in loader:
        preds.append(model(exog, node_idx, node_features).detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    if not preds:
        return float("inf")
    return float(mean_absolute_error(np.concatenate(ys), np.concatenate(preds)))


@torch.no_grad()
def predict(model: MetadataGraphRegressor, node_features: torch.Tensor, loader: DataLoader) -> np.ndarray:
    model.eval()
    preds = []
    for exog, node_idx, _ in loader:
        preds.append(model(exog, node_idx, node_features).detach().cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


def per_building_metrics(predictions: pd.DataFrame, model_name: str, graph_name: str, k: int, baseline_path: Path) -> pd.DataFrame:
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
            }
        )
    out = pd.DataFrame(rows)
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)[["building_id", "mae"]].rename(columns={"mae": "baseline_mae"})
        out = out.merge(baseline, on="building_id", how="left")
        out["relative_improvement"] = (out["baseline_mae"] - out["mae"]) / out["baseline_mae"]
        out["negative_transfer"] = out["mae"] > out["baseline_mae"]
    else:
        out["baseline_mae"] = np.nan
        out["relative_improvement"] = np.nan
        out["negative_transfer"] = np.nan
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
    parser = argparse.ArgumentParser(description="Metadata-only MLP/GraphSAGE baselines for P1 cold-start.")
    parser.add_argument("--graph", default="g_semantic")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--variant", default="metadata_mlp", choices=["metadata_mlp", "graphsage"])
    parser.add_argument("--gnn-arch", default="sage", choices=["sage", "gat", "gin"])
    parser.add_argument("--node-feature-set", default="all", choices=["semantic", "all"])
    parser.add_argument("--reliability-gate", action="store_true")
    parser.add_argument("--train-neighbor-only", action="store_true")
    parser.add_argument("--distance-weighted", action="store_true")
    parser.add_argument("--edge-aware", action="store_true")
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--edge-weight-file", default=None)
    parser.add_argument("--node-embedding-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-prefix", default="p1", help="Prefix for split files (p1 or p2)")
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--valid-start", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--max-train-rows", type=int, default=240_000)
    parser.add_argument("--max-valid-rows", type=int, default=60_000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--graph-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    train_split = read_split("train", args.split_prefix)
    valid_split = read_split("valid", args.split_prefix)
    test_split = read_split("test", args.split_prefix)
    train_buildings = train_split["building_id"].tolist()
    valid_buildings = valid_split["building_id"].tolist()
    test_buildings = test_split["building_id"].tolist()
    all_buildings = sorted(set(train_buildings + valid_buildings + test_buildings))
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

    node_features, node_index = build_node_features(metadata, set(train_buildings), args.node_feature_set, args.node_embedding_file)
    graph_name_for_tensors = "g_self" if args.variant == "metadata_mlp" else args.graph
    src, dst, degree, edge_weight, edge_attr = load_graph_tensors(
        graph_name_for_tensors,
        args.k,
        node_index,
        set(train_buildings),
        args.train_neighbor_only,
        args.distance_weighted,
        args.tau,
        metadata,
        args.edge_weight_file,
    )
    reliability = load_reliability(graph_name_for_tensors, args.k, metadata, node_index)

    print("Loading electricity and metadata-only frames...")
    electricity = read_electricity(all_buildings, args.sample_every_hours)
    frame = make_frame(electricity, all_buildings, metadata)
    train_end = pd.Timestamp(args.train_end)
    valid_start = pd.Timestamp(args.valid_start)
    test_start = pd.Timestamp(args.test_start)
    train_df = frame[(frame["building_id"].isin(train_buildings)) & (frame["timestamp"] < train_end)].copy()
    valid_df = frame[(frame["building_id"].isin(valid_buildings)) & (frame["timestamp"] >= valid_start) & (frame["timestamp"] < test_start)].copy()
    test_df = frame[(frame["building_id"].isin(test_buildings)) & (frame["timestamp"] >= test_start)].copy()
    mean, std = fit_exog_stats(train_df)
    valid_eval_df = valid_df.copy()
    train_df = sample_frame(train_df, args.max_train_rows, args.seed)
    valid_df = sample_frame(valid_df, args.max_valid_rows, args.seed)

    train_exog, train_node_idx, train_target, _ = frame_to_arrays(train_df, node_index, mean, std)
    valid_exog, valid_node_idx, valid_target, _ = frame_to_arrays(valid_df, node_index, mean, std)
    valid_eval_exog, valid_eval_node_idx, valid_eval_target, valid_eval_building_ids = frame_to_arrays(valid_eval_df, node_index, mean, std)
    test_exog, test_node_idx, test_target, test_building_ids = frame_to_arrays(test_df, node_index, mean, std)
    print(
        f"variant={args.variant} graph={args.graph}_k{args.k} feature_set={args.node_feature_set} "
        f"reliability_gate={args.reliability_gate} train_neighbor_only={args.train_neighbor_only} "
        f"distance_weighted={args.distance_weighted} edge_aware={args.edge_aware} "
        f"edge_weight_file={args.edge_weight_file} "
        f"node_embedding_file={args.node_embedding_file} "
        f"rows train={len(train_target)} valid={len(valid_target)} test={len(test_target)}"
    )

    train_loader = DataLoader(RowDataset(train_exog, train_node_idx, train_target), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(RowDataset(valid_exog, valid_node_idx, valid_target), batch_size=args.batch_size, shuffle=False)
    valid_eval_loader = DataLoader(
        RowDataset(valid_eval_exog, valid_eval_node_idx, valid_eval_target),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(RowDataset(test_exog, test_node_idx, test_target), batch_size=args.batch_size, shuffle=False)
    model = MetadataGraphRegressor(
        n_exog_features=len(EXOG_COLS),
        n_node_features=node_features.shape[1],
        src=src,
        dst=dst,
        degree=degree,
        edge_weight=edge_weight,
        edge_attr=edge_attr,
        reliability=reliability,
        hidden=args.hidden,
        graph_layers=0 if args.variant == "metadata_mlp" else args.graph_layers,
        dropout=args.dropout,
        reliability_gate=args.reliability_gate,
        edge_aware=args.edge_aware,
        gnn_arch=args.gnn_arch,
    )
    model = train_model(model, node_features, train_loader, valid_loader, args)
    valid_pred = predict(model, node_features, valid_eval_loader)
    pred = predict(model, node_features, test_loader)
    valid_predictions = pd.DataFrame(
        {
            "building_id": valid_eval_building_ids,
            "target": valid_eval_target,
            "prediction": valid_pred,
        }
    )
    predictions = pd.DataFrame(
        {
            "building_id": test_building_ids,
            "target": test_target,
            "prediction": pred,
        }
    )

    if args.variant == "metadata_mlp":
        model_name = "metadata_mlp"
    else:
        gate_tag = "_rg" if args.reliability_gate else ""
        model_name = f"metadata_{args.gnn_arch}{gate_tag}_l{args.graph_layers}"
    baseline_path = TABLES_DIR / f"metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k{args.k}_{args.node_feature_set}_sample{args.sample_every_hours}h_seed{args.seed}.csv"
    if args.variant == "metadata_mlp":
        baseline_path = Path("__no_baseline__")
    per_building = per_building_metrics(predictions, model_name, args.graph, args.k, baseline_path)
    summary = summarize(per_building)

    graph_label = "g_self" if args.variant == "metadata_mlp" else args.graph
    suffix = (
        f"{args.variant}_{graph_label}_k{args.k}_{args.node_feature_set}"
        f"_h{args.hidden}_d{args.dropout:g}_sample{args.sample_every_hours}h_seed{args.seed}"
    )
    if args.variant == "graphsage":
        suffix += f"_{args.gnn_arch}_gl{args.graph_layers}_{'rg1' if args.reliability_gate else 'rg0'}"
        if args.train_neighbor_only:
            suffix += "_trainonly"
        if args.distance_weighted:
            suffix += f"_dw_tau{args.tau:g}"
        if args.edge_aware:
            suffix += "_edgeaware"
        if args.edge_weight_file:
            suffix += "_prew"
    if args.node_embedding_file:
        suffix += "_preemb"
    valid_predictions.to_csv(TABLES_DIR / f"valid_predictions_metadata_graph_p1_{suffix}.csv", index=False)
    predictions.to_csv(TABLES_DIR / f"predictions_metadata_graph_p1_{suffix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"metrics_by_building_metadata_graph_p1_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"baseline_metadata_graph_p1_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
