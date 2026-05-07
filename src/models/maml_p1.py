"""FOMAML-ANIL calibration for cold-start building energy forecasting.

Meta-learning strategy (ANIL = Almost No Inner Loop):
  1. Pre-train encoder + head normally.
  2. Meta-fine-tune: episodic training where the inner loop adapts only the
     prediction head; the encoder is frozen during the inner loop but receives
     gradients via the outer-loop query loss (FOMAML, first-order only).
  3. Test time: take K gradient steps on head using first N days of new
     building, then predict the rest.

Comparison produced:
  bias  -- simple per-building offset (mean residual)
  maml  -- FOMAML-ANIL adapted head

Usage:
    python src/models/maml_p1.py
    python src/models/maml_p1.py --split-prefix p2 --seeds 42

Output:
    results/tables/maml_curve_{prefix}.csv
    results/tables/maml_by_building_{prefix}.csv
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
FEWSHOT_DAYS = [0, 1, 7, 30]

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


# ---------------------------------------------------------------------------
# Tensor utilities
# ---------------------------------------------------------------------------

def _rows_to_tensors(
    df: pd.DataFrame,
    nidx_val: int,
    exog_mean: np.ndarray,
    exog_std: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    arr = df[EXOG_COLS].to_numpy(dtype="float32")
    arr = np.where(np.isfinite(arr), arr, exog_mean)
    exog = (arr - exog_mean) / exog_std
    nidx = torch.full((len(df),), nidx_val, dtype=torch.long)
    y = torch.tensor(df["target"].to_numpy(dtype="float32"))
    return torch.tensor(exog, dtype=torch.float32), nidx, y


def _encode_no_grad(
    model: MetadataGraphRegressor,
    exog: torch.Tensor,
    nidx: torch.Tensor,
    node_features: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        exog_h = model.exog_encoder(exog)
        node_h = model.node_embeddings(node_features)[nidx]
        return torch.cat([exog_h, node_h], dim=-1)


def _encode_with_grad(
    model: MetadataGraphRegressor,
    exog: torch.Tensor,
    nidx: torch.Tensor,
    node_features: torch.Tensor,
) -> torch.Tensor:
    exog_h = model.exog_encoder(exog)
    node_h = model.node_embeddings(node_features)[nidx]
    return torch.cat([exog_h, node_h], dim=-1)


def _apply_head(h: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    """Forward through model.head with explicit param list.

    head = Sequential(Linear(h*2, h), ReLU, Dropout, Linear(h, 1))
    params order = list(model.head.parameters()): [w0, b0, w1, b1]
    Dropout is skipped (test-time semantics; head is in eval).
    """
    x = F.linear(h, params[0], params[1])
    x = F.relu(x)
    x = F.linear(x, params[2], params[3])
    return x.squeeze(-1)


# ---------------------------------------------------------------------------
# Inner loop (shared by meta-training and test-time adaptation)
# ---------------------------------------------------------------------------

def _inner_loop(
    support_h: torch.Tensor,
    support_y: torch.Tensor,
    params: list[torch.Tensor],
    inner_lr: float,
    inner_steps: int,
    retain_graph: bool = False,
) -> list[torch.Tensor]:
    """First-order inner-loop adaptation of params on support set.

    For meta-training: pass list(model.head.parameters()) so gradients
    flow back to the model in the outer loop.
    For test-time: pass [p.clone().requires_grad_(True) ...] for isolation.
    """
    for _ in range(inner_steps):
        pred = _apply_head(support_h.detach(), params)
        loss = F.l1_loss(pred, support_y)
        grads = torch.autograd.grad(
            loss, params,
            create_graph=False,
            allow_unused=True,
            retain_graph=retain_graph,
        )
        params = [
            p - inner_lr * (g if g is not None else torch.zeros_like(p))
            for p, g in zip(params, grads)
        ]
    return params


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_data(
    cfg: dict,
    seed: int,
    split_prefix: str = "p1",
    sample_every_hours: int = 12,
    train_end: str = "2016-11-01",
    valid_start: str = "2016-11-01",
    test_start: str = "2017-01-01",
) -> dict:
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

    electricity = read_electricity(all_buildings, sample_every_hours)
    frame = make_frame(electricity, all_buildings, metadata)

    train_end_ts = pd.Timestamp(train_end)
    valid_start_ts = pd.Timestamp(valid_start)
    test_start_ts = pd.Timestamp(test_start)

    train_frame = frame[
        frame["building_id"].isin(train_buildings) & (frame["timestamp"] < train_end_ts)
    ].copy()
    valid_frame = frame[
        frame["building_id"].isin(valid_buildings)
        & (frame["timestamp"] >= valid_start_ts)
        & (frame["timestamp"] < test_start_ts)
    ].copy()
    test_frame = frame[
        frame["building_id"].isin(test_buildings) & (frame["timestamp"] >= test_start_ts)
    ].copy()

    exog_mean, exog_std = fit_exog_stats(train_frame)
    exog_mean_np = exog_mean.to_numpy()
    exog_std_np = exog_std.to_numpy()

    return dict(
        cfg=cfg,
        train_buildings=train_buildings,
        valid_buildings=valid_buildings,
        test_buildings=test_buildings,
        train_frame=train_frame,
        valid_frame=valid_frame,
        test_frame=test_frame,
        node_features=node_features,
        node_index=node_index,
        src=src, dst=dst, degree=degree,
        edge_weight=edge_weight, edge_attr=edge_attr,
        reliability=reliability,
        exog_mean=exog_mean,
        exog_std=exog_std,
        exog_mean_np=exog_mean_np,
        exog_std_np=exog_std_np,
    )


# ---------------------------------------------------------------------------
# Standard pre-training
# ---------------------------------------------------------------------------

def pretrain(
    data: dict,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_train_rows: int = 240_000,
    max_valid_rows: int = 60_000,
    seed: int = 42,
) -> MetadataGraphRegressor:
    cfg = data["cfg"]
    node_features = data["node_features"]

    train_sampled = sample_frame(data["train_frame"], max_train_rows, seed)
    valid_sampled = sample_frame(data["valid_frame"], max_valid_rows, seed)

    train_exog, train_nidx, train_y, _ = frame_to_arrays(
        train_sampled, data["node_index"], data["exog_mean"], data["exog_std"]
    )
    valid_exog, valid_nidx, valid_y, _ = frame_to_arrays(
        valid_sampled, data["node_index"], data["exog_mean"], data["exog_std"]
    )

    train_loader = DataLoader(
        RowDataset(train_exog, train_nidx, train_y), batch_size=batch_size, shuffle=True
    )
    valid_loader = DataLoader(
        RowDataset(valid_exog, valid_nidx, valid_y), batch_size=batch_size, shuffle=False
    )

    model = MetadataGraphRegressor(
        n_exog_features=len(EXOG_COLS),
        n_node_features=node_features.shape[1],
        src=data["src"], dst=data["dst"], degree=data["degree"],
        edge_weight=data["edge_weight"], edge_attr=data["edge_attr"],
        reliability=data["reliability"],
        hidden=cfg["hidden"],
        graph_layers=cfg["graph_layers"],
        dropout=cfg["dropout"],
        reliability_gate=cfg["reliability_gate"],
        edge_aware=cfg["edge_aware"],
    )

    _args = types.SimpleNamespace(
        epochs=epochs, patience=patience, lr=lr, weight_decay=weight_decay
    )
    return train_model(model, node_features, train_loader, valid_loader, _args)


# ---------------------------------------------------------------------------
# Meta-fine-tuning (FOMAML-ANIL)
# ---------------------------------------------------------------------------

def meta_finetune(
    model: MetadataGraphRegressor,
    data: dict,
    inner_lr: float = 0.05,
    inner_steps: int = 5,
    meta_lr: float = 3e-4,
    meta_epochs: int = 5,
    meta_batch_size: int = 32,
    support_days_options: list[int] | None = None,
    query_days: int = 30,
    seed: int = 42,
) -> MetadataGraphRegressor:
    """Episodic FOMAML-ANIL: outer loop updates encoder + head initialization."""
    if support_days_options is None:
        support_days_options = [1, 7]

    node_features = data["node_features"]
    node_index = data["node_index"]
    exog_mean_np = data["exog_mean_np"]
    exog_std_np = data["exog_std_np"]
    train_frame = data["train_frame"]

    # Build per-building frames with sufficient temporal span
    min_span = max(support_days_options) + query_days + 5
    building_frames: dict[str, pd.DataFrame] = {}
    for bid, grp in train_frame.groupby("building_id", sort=False):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        span = int((grp["timestamp"].iloc[-1] - grp["timestamp"].iloc[0]).days)
        if span >= min_span and bid in node_index:
            building_frames[bid] = grp

    print(f"  [meta] {len(building_frames)} training buildings for episodic sampling.")
    if not building_frames:
        return model

    optimizer = torch.optim.Adam(model.parameters(), lr=meta_lr)
    rng = random.Random(seed)

    for epoch in range(meta_epochs):
        model.train()
        buildings = list(building_frames.keys())
        rng.shuffle(buildings)

        epoch_meta_loss = 0.0
        n_batches = 0

        for batch_start in range(0, len(buildings), meta_batch_size):
            batch_bids = buildings[batch_start: batch_start + meta_batch_size]
            optimizer.zero_grad()
            n_valid = 0

            for bid in batch_bids:
                grp = building_frames[bid]
                ts = grp["timestamp"].to_numpy()
                nidx_val = node_index[bid]

                # Sample a random support window
                sup_days = rng.choice(support_days_options)
                total_days = int((ts[-1] - ts[0]) / np.timedelta64(1, "D"))
                max_offset = total_days - sup_days - query_days
                if max_offset <= 0:
                    continue
                start_offset = rng.randint(0, max_offset)
                t0 = ts[0] + np.timedelta64(start_offset, "D")
                t1 = t0 + np.timedelta64(sup_days, "D")
                t2 = t1 + np.timedelta64(query_days, "D")

                sup_mask = (ts >= t0) & (ts < t1)
                qry_mask = (ts >= t1) & (ts < t2)
                if sup_mask.sum() < 2 or qry_mask.sum() < 4:
                    continue

                sup_exog, sup_nidx, sup_y = _rows_to_tensors(
                    grp[sup_mask], nidx_val, exog_mean_np, exog_std_np
                )
                qry_exog, qry_nidx, qry_y = _rows_to_tensors(
                    grp[qry_mask], nidx_val, exog_mean_np, exog_std_np
                )

                # Inner loop: adapt head on support (encoder frozen, first-order)
                support_h = _encode_no_grad(model, sup_exog, sup_nidx, node_features)
                head_params = list(model.head.parameters())  # live params for grad flow
                adapted = _inner_loop(support_h, sup_y, head_params, inner_lr, inner_steps)

                # Outer loss: query with adapted head, gradient flows to encoder
                query_h = _encode_with_grad(model, qry_exog, qry_nidx, node_features)
                query_pred = _apply_head(query_h, adapted)
                task_loss = F.l1_loss(query_pred, qry_y)

                if task_loss.requires_grad:
                    (task_loss / meta_batch_size).backward()
                    epoch_meta_loss += task_loss.item()
                    n_valid += 1

            if n_valid > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                n_batches += 1

        avg = epoch_meta_loss / max(n_batches * meta_batch_size, 1)
        print(f"  meta_epoch={epoch + 1}/{meta_epochs}  avg_task_loss={avg:.6f}")

    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: MetadataGraphRegressor,
    data: dict,
    method: str,
    inner_lr: float,
    inner_steps: int,
    fewshot_days: list[int],
) -> pd.DataFrame:
    """Evaluate on test buildings.

    method: 'bias' (scalar offset) or 'maml' (ANIL head adaptation).
    """
    model.eval()
    node_features = data["node_features"]
    node_index = data["node_index"]
    exog_mean_np = data["exog_mean_np"]
    exog_std_np = data["exog_std_np"]
    test_frame = data["test_frame"]

    rows = []
    for n_days in fewshot_days:
        calib_end = TEST_START + pd.Timedelta(days=n_days)

        for bid, grp in test_frame.groupby("building_id", sort=False):
            if bid not in node_index:
                continue
            grp = grp.sort_values("timestamp")
            nidx_val = node_index[bid]

            eval_df = grp[grp["timestamp"] >= calib_end]
            if len(eval_df) < 5:
                continue

            eval_exog, eval_nidx, eval_y_t = _rows_to_tensors(
                eval_df, nidx_val, exog_mean_np, exog_std_np
            )
            eval_y = eval_y_t.numpy()

            eval_h = _encode_no_grad(model, eval_exog, eval_nidx, node_features)
            base_params = [p.detach().clone() for p in model.head.parameters()]

            with torch.no_grad():
                base_pred = _apply_head(eval_h, base_params).numpy()

            if n_days == 0:
                pred = base_pred
            else:
                sup_df = grp[grp["timestamp"] < calib_end]
                if len(sup_df) < 2:
                    pred = base_pred
                elif method == "bias":
                    sup_exog, sup_nidx, sup_y_t = _rows_to_tensors(
                        sup_df, nidx_val, exog_mean_np, exog_std_np
                    )
                    sup_h = _encode_no_grad(model, sup_exog, sup_nidx, node_features)
                    with torch.no_grad():
                        sup_pred = _apply_head(sup_h, base_params).numpy()
                    bias = float((sup_df["target"].to_numpy(dtype="float32") - sup_pred).mean())
                    pred = base_pred + bias
                else:  # maml
                    sup_exog, sup_nidx, sup_y_t = _rows_to_tensors(
                        sup_df, nidx_val, exog_mean_np, exog_std_np
                    )
                    sup_h = _encode_no_grad(model, sup_exog, sup_nidx, node_features)
                    adapt_params = [p.clone().requires_grad_(True) for p in base_params]
                    adapted = _inner_loop(sup_h, sup_y_t, adapt_params, inner_lr, inner_steps)
                    with torch.no_grad():
                        pred = _apply_head(eval_h, [p.detach() for p in adapted]).numpy()

            mae = mean_absolute_error(eval_y, pred)
            rmse = math.sqrt(mean_squared_error(eval_y, pred))
            rows.append(dict(
                building_id=bid,
                n_days=n_days,
                method=method,
                n=len(eval_y),
                mae=float(mae),
                rmse=float(rmse),
            ))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["mlp", "gnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument("--split-prefix", default="p1")
    parser.add_argument("--fewshot-days", nargs="+", type=int, default=FEWSHOT_DAYS)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--pretrain-epochs", type=int, default=12)
    parser.add_argument("--pretrain-patience", type=int, default=3)
    parser.add_argument("--meta-epochs", type=int, default=5)
    parser.add_argument("--meta-batch-size", type=int, default=32)
    parser.add_argument("--inner-lr", type=float, default=0.05)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--meta-lr", type=float, default=3e-4)
    parser.add_argument("--support-days", nargs="+", type=int, default=[1, 7])
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pfx = args.split_prefix

    def _ckpt_path(variant: str, seed: int) -> Path:
        return TABLES_DIR / f"maml_ckpt_{pfx}_{variant}_seed{seed}.csv"

    def _load_existing_checkpoints() -> list[pd.DataFrame]:
        frames = []
        for v in args.variants:
            for s in args.seeds:
                p = _ckpt_path(v, s)
                if p.exists():
                    frames.append(pd.read_csv(p))
        return frames

    # Collect any already-completed checkpoints
    all_by_building: list[pd.DataFrame] = _load_existing_checkpoints()
    if all_by_building:
        done = {(r["variant"], r["seed"]) for df in all_by_building for _, r in df.drop_duplicates(["variant","seed"]).iterrows()}
        print(f"Resuming: found checkpoints for {done}")
    else:
        done = set()

    for variant in args.variants:
        cfg = VARIANT_CONFIGS[variant]
        for seed in args.seeds:
            if (variant, seed) in done:
                print(f"\n=== Variant: {variant}  Seed: {seed} — already done, skipping ===")
                continue

            print(f"\n=== Variant: {variant}  Seed: {seed} ===")
            torch.manual_seed(seed)
            np.random.seed(seed)

            print("  Loading data...")
            data = load_all_data(cfg, seed, split_prefix=pfx,
                                 sample_every_hours=args.sample_every_hours)

            print("  Pre-training (standard)...")
            model_standard = pretrain(data, epochs=args.pretrain_epochs,
                                      patience=args.pretrain_patience, seed=seed)

            print("  Meta-fine-tuning (FOMAML-ANIL)...")
            model_meta = copy.deepcopy(model_standard)
            model_meta = meta_finetune(
                model_meta, data,
                inner_lr=args.inner_lr,
                inner_steps=args.inner_steps,
                meta_lr=args.meta_lr,
                meta_epochs=args.meta_epochs,
                meta_batch_size=args.meta_batch_size,
                support_days_options=args.support_days,
                seed=seed,
            )

            seed_frames: list[pd.DataFrame] = []
            for method, mdl in [("bias", model_standard), ("maml", model_meta)]:
                print(f"  Evaluating {method}...")
                df = evaluate(mdl, data, method,
                              inner_lr=args.inner_lr, inner_steps=args.inner_steps,
                              fewshot_days=args.fewshot_days)
                df["variant"] = variant
                df["seed"] = seed
                seed_frames.append(df)

                for n_days, grp in df.groupby("n_days"):
                    print(f"    [{method}] n_days={n_days:2d}: macro_mae={grp['mae'].mean():.6f}")

            # Save checkpoint immediately so a crash on the next seed doesn't lose this work
            ckpt = pd.concat(seed_frames, ignore_index=True)
            ckpt.to_csv(_ckpt_path(variant, seed), index=False)
            print(f"  Checkpoint saved: {_ckpt_path(variant, seed).name}")
            all_by_building.append(ckpt)

    # Merge all results into final outputs
    if all_by_building:
        full_df = pd.concat(all_by_building, ignore_index=True)
        full_df.to_csv(TABLES_DIR / f"maml_by_building_{pfx}.csv", index=False)

        all_curves = []
        for (variant, seed, method, n_days), grp in full_df.groupby(["variant","seed","method","n_days"]):
            all_curves.append(dict(
                variant=variant, seed=seed, method=method,
                n_days=int(n_days),
                n_buildings=int(grp["building_id"].nunique()),
                macro_mae=float(grp["mae"].mean()),
                median_mae=float(grp["mae"].median()),
                p90_mae=float(grp["mae"].quantile(0.90)),
            ))

        curve_df = pd.DataFrame(all_curves)
        curve_df.to_csv(TABLES_DIR / f"maml_curve_{pfx}.csv", index=False)
        print("\n=== Summary: macro_mae by variant / method / n_days (mean over seeds) ===")
        print(
            curve_df.groupby(["variant", "method", "n_days"])["macro_mae"]
            .mean()
            .reset_index()
            .to_string(index=False)
        )

    print(f"\nWrote to {TABLES_DIR}")


if __name__ == "__main__":
    main()
