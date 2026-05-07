from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score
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
ELECTRICITY_PATH = BDG2_DIR / "data" / "meters" / "cleaned" / "electricity_cleaned.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
TABLES_DIR = PROJECT_DIR / "results" / "tables"


class PairDataset(Dataset):
    def __init__(self, i: np.ndarray, j: np.ndarray, y: np.ndarray):
        self.i = i.astype("int64")
        self.j = j.astype("int64")
        self.y = y.astype("float32")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.i[idx], dtype=torch.long),
            torch.tensor(self.j[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class NodeReliabilityEncoder(nn.Module):
    def __init__(self, n_features: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, emb_dim),
        )
        self.scale = nn.Parameter(torch.tensor(8.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return nn.functional.normalize(z, dim=-1)

    def forward(self, x: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        z = self.embeddings(x)
        sim = (z[i] * z[j]).sum(dim=-1)
        return torch.sigmoid(self.scale.clamp(0.1, 30.0) * sim + self.bias)


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS_DIR / f"p1_{name}_buildings.csv")


def read_electricity(buildings: list[str], sample_every_hours: int) -> pd.DataFrame:
    df = pd.read_csv(ELECTRICITY_PATH, usecols=["timestamp"] + buildings, parse_dates=["timestamp"])
    if sample_every_hours > 1:
        df = df[df["timestamp"].dt.hour.mod(sample_every_hours).eq(0)].copy()
    return df


def make_target_wide(electricity: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    sqm = metadata.set_index("building_id")["sqm"].astype(float)
    out = electricity.copy()
    for building_id in out.columns:
        if building_id == "timestamp":
            continue
        out[building_id] = np.log1p(out[building_id].clip(lower=0) / float(sqm.loc[building_id]))
    return out


def build_node_features(metadata: pd.DataFrame, train_buildings: set[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    metadata = metadata.sort_values("building_id").reset_index(drop=True)
    numeric_cols = [
        "log_sqm",
        "yearbuilt",
        "numberoffloors",
        "lat",
        "lng",
        "climate_airTemperature_mean",
        "climate_airTemperature_std",
        "climate_windSpeed_mean",
        "climate_windSpeed_std",
    ]
    categorical_cols = ["site_id", "primaryspaceusage", "sub_primaryspaceusage", "industry", "subindustry", "timezone"]
    for col in numeric_cols:
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")
    train_mask = metadata["building_id"].isin(train_buildings)
    mean = metadata.loc[train_mask, numeric_cols].mean(numeric_only=True)
    std = metadata.loc[train_mask, numeric_cols].std(numeric_only=True).replace(0, 1.0)
    numeric = ((metadata[numeric_cols].fillna(mean) - mean) / std).astype("float32")
    categoricals = pd.get_dummies(metadata[categorical_cols].fillna("missing").astype(str), dtype="float32")
    features = pd.concat([metadata[["building_id"]], numeric, categoricals], axis=1)
    return features, mean, std


def sample_pairs(
    target_wide: pd.DataFrame,
    train_buildings: list[str],
    node_index: dict[str, int],
    max_pairs: int,
    seed: int,
) -> pd.DataFrame:
    values = target_wide.set_index("timestamp")
    rng = np.random.default_rng(seed)
    candidate_pairs = []
    n = len(train_buildings)
    for _ in range(max_pairs * 3):
        a_idx, b_idx = rng.integers(0, n, size=2)
        if a_idx == b_idx:
            continue
        a = train_buildings[a_idx]
        b = train_buildings[b_idx]
        if a > b:
            a, b = b, a
        candidate_pairs.append((a, b))
        if len(candidate_pairs) >= max_pairs:
            break
    candidate_pairs = list(dict.fromkeys(candidate_pairs))
    rows = []
    for a, b in candidate_pairs:
        pair = values[[a, b]].dropna()
        if len(pair) < 50:
            continue
        mae = float(np.mean(np.abs(pair[a].to_numpy() - pair[b].to_numpy())))
        corr = float(pair[a].corr(pair[b])) if pair[a].std() > 0 and pair[b].std() > 0 else 0.0
        rows.append({"i": node_index[a], "j": node_index[b], "behavior_mae": mae, "behavior_corr": 0.0 if not np.isfinite(corr) else corr})
    pairs = pd.DataFrame(rows)
    scale = max(float(pairs["behavior_mae"].median()), 1e-6)
    pairs["target"] = np.exp(-pairs["behavior_mae"] / scale)
    return pairs


def train_model(
    model: NodeReliabilityEncoder,
    x: torch.Tensor,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
) -> NodeReliabilityEncoder:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.SmoothL1Loss()
    best_state = None
    best_valid = float("inf")
    patience_left = patience
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for i, j, y in train_loader:
            optimizer.zero_grad()
            pred = model(x, i, j)
            loss = loss_fn(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        valid_mae, valid_r2 = evaluate(model, x, valid_loader)
        print(f"epoch={epoch} train_loss={np.mean(losses):.6f} valid_mae={valid_mae:.6f} valid_r2={valid_r2:.4f}")
        if valid_mae < best_valid:
            best_valid = valid_mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model: NodeReliabilityEncoder, x: torch.Tensor, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    preds = []
    ys = []
    for i, j, y in loader:
        preds.append(model(x, i, j).numpy())
        ys.append(y.numpy())
    pred = np.concatenate(preds)
    true = np.concatenate(ys)
    return float(mean_absolute_error(true, pred)), float(r2_score(true, pred))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain node embeddings from train-train behavioral similarity.")
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs", type=int, default=60000)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_splits = pd.concat([read_split("train"), read_split("valid"), read_split("test")], ignore_index=True)
    train_buildings = read_split("train")["building_id"].tolist()
    all_buildings = all_splits["building_id"].tolist()
    metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()
    node_features, _, _ = build_node_features(metadata, set(train_buildings))
    node_index = {building_id: idx for idx, building_id in enumerate(node_features["building_id"])}
    x = torch.tensor(node_features.drop(columns=["building_id"]).to_numpy(dtype="float32"))

    electricity = read_electricity(train_buildings, args.sample_every_hours)
    electricity = electricity[electricity["timestamp"] < pd.Timestamp(args.train_end)].copy()
    target_wide = make_target_wide(electricity, metadata)
    pairs = sample_pairs(target_wide, train_buildings, node_index, args.max_pairs, args.seed)
    train_pairs = pairs.sample(frac=0.8, random_state=args.seed)
    valid_pairs = pairs.drop(train_pairs.index)
    train_loader = DataLoader(PairDataset(train_pairs["i"].to_numpy(), train_pairs["j"].to_numpy(), train_pairs["target"].to_numpy()), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(PairDataset(valid_pairs["i"].to_numpy(), valid_pairs["j"].to_numpy(), valid_pairs["target"].to_numpy()), batch_size=args.batch_size, shuffle=False)
    model = NodeReliabilityEncoder(x.shape[1], args.hidden, args.emb_dim, args.dropout)
    model = train_model(model, x, train_loader, valid_loader, args.epochs, args.patience, args.lr, args.weight_decay)
    valid_mae, valid_r2 = evaluate(model, x, valid_loader)
    with torch.no_grad():
        emb = model.embeddings(x).numpy()
    emb_cols = [f"pre_emb_{i:02d}" for i in range(emb.shape[1])]
    out = pd.DataFrame(emb, columns=emb_cols)
    out.insert(0, "building_id", node_features["building_id"].to_numpy())
    summary = pd.DataFrame(
        [
            {
                "seed": args.seed,
                "pairs": len(pairs),
                "valid_mae": valid_mae,
                "valid_r2": valid_r2,
                "emb_dim": args.emb_dim,
                "hidden": args.hidden,
                "dropout": args.dropout,
            }
        ]
    )
    suffix = f"sample{args.sample_every_hours}h_seed{args.seed}_e{args.emb_dim}"
    out.to_csv(TABLES_DIR / f"pretrained_node_embeddings_{suffix}.csv", index=False)
    pairs.to_csv(TABLES_DIR / f"node_pretrain_pairs_{suffix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"node_pretrain_summary_{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
