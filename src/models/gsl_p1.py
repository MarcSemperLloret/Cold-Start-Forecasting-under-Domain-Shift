"""
Graph Structure Learning (GSL) for cold-start building energy forecasting.

Replaces the fixed k-NN graph in GraphSAGE with a *learned* edge-scoring
function trained end-to-end alongside the GNN.  The scorer takes the raw
metadata features of both endpoint buildings and the precomputed edge
attributes, and outputs a weight in (0, 1).

Why this matters (CS-journal motivation):
  A reviewer can always argue that the fixed k-NN graph is suboptimal.  GSL
  eliminates that objection: if even a *learned* graph structure fails to
  produce consistent gains over the metadata MLP, the bottleneck is not the
  topology but the inherent unpredictability of building-level offsets from
  static metadata.

Inductive guarantee:
  The scorer operates only on metadata features — never on consumption — so
  test-to-train edges can be scored at deployment time without any data
  leakage.

Usage:
    python src/models/gsl_p1.py --seed 42 --split-prefix p1
    python src/models/gsl_p1.py --seeds 42 7 123 --split-prefix p1

Output (same format as metadata_graph_p1.py):
    results/tables/baseline_gsl_p1_{suffix}.csv
    results/tables/metrics_by_building_gsl_p1_{suffix}.csv
    results/tables/predictions_gsl_p1_{suffix}.csv
"""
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
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.metadata_graph_p1 import (  # noqa: E402
    EXOG_COLS,
    GRAPHS_DIR,
    PROCESSED_DIR,
    SPLITS_DIR,
    TABLES_DIR,
    GraphSAGELayer,
    GATLayer,
    GINLayer,
    RowDataset,
    build_node_features,
    fit_exog_stats,
    frame_to_arrays,
    load_graph_tensors,
    load_reliability,
    make_frame,
    per_building_metrics,
    read_electricity,
    read_split,
    sample_frame,
    summarize,
    train_model,
)


# ── GSL model ─────────────────────────────────────────────────────────────────

class GSLGraphRegressor(nn.Module):
    """
    MetadataGraphRegressor with a *learned* edge-weight function.

    The GraphStructureLearner scores each candidate edge from the raw
    metadata features of its endpoints, producing dynamic edge weights that
    are multiplied with the precomputed distance weights before message
    passing.  This is the only architectural difference from the fixed-graph
    GraphSAGE baseline.
    """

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
        gsl_hidden: int = 32,
    ):
        super().__init__()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("degree", degree)
        self.register_buffer("edge_weight", edge_weight)
        self.register_buffer("edge_attr", edge_attr)
        self.register_buffer("reliability", reliability)
        self.reliability_gate = reliability_gate

        edge_dim = edge_attr.shape[1]

        # Standard encoders (identical to MetadataGraphRegressor)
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

        # GSL scorer: raw node features × 2 + edge attributes → scalar weight
        # Operates on *raw* (pre-encoding) node features so it is independent
        # of the GNN layers and can score test-to-train edges directly from
        # publicly available metadata.
        self.gsl_scorer = nn.Sequential(
            nn.Linear(n_node_features * 2 + edge_dim, gsl_hidden),
            nn.ReLU(),
            nn.Linear(gsl_hidden, gsl_hidden),
            nn.ReLU(),
            nn.Linear(gsl_hidden, 1),
            nn.Sigmoid(),
        )

        layer_cls = {"sage": GraphSAGELayer, "gat": GATLayer, "gin": GINLayer}[gnn_arch]
        self.sage = nn.ModuleList(
            [layer_cls(hidden, edge_dim, dropout, edge_aware) for _ in range(graph_layers)]
        )
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    # ── Learned edge weights ─────────────────────────────────────────────────

    def _gsl_edge_weights(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        Score all candidate edges from raw metadata features of endpoints.

        Returns element-wise product of precomputed distance weights and the
        learned scores, preserving the inductive invariant that weights are
        derived purely from metadata.
        """
        gsl_input = torch.cat(
            [node_features[self.src], node_features[self.dst], self.edge_attr],
            dim=-1,
        )
        learned = self.gsl_scorer(gsl_input).squeeze(-1)  # (n_edges,)
        return self.edge_weight * learned

    # ── GNN forward (replaces fixed edge_weight) ──────────────────────────────

    def node_embeddings(self, node_features: torch.Tensor) -> torch.Tensor:
        h0 = self.node_encoder(node_features)
        h = h0
        combined_w = self._gsl_edge_weights(node_features)
        for layer in self.sage:
            h = layer(h, self.src, self.dst, self.degree, combined_w, self.edge_attr)
        if self.sage:
            gate = self.gate(torch.cat([h0, h], dim=-1))
            if self.reliability_gate:
                gate = gate * self.reliability.unsqueeze(-1)
            h = h0 + gate * h
        return h

    def forward(
        self,
        exog: torch.Tensor,
        node_idx: torch.Tensor,
        node_features: torch.Tensor,
    ) -> torch.Tensor:
        exog_h = self.exog_encoder(exog)
        node_h = self.node_embeddings(node_features)[node_idx]
        return self.head(torch.cat([exog_h, node_h], dim=-1)).squeeze(-1)


# ── Evaluation helpers ────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate_loader(
    model: GSLGraphRegressor,
    node_features: torch.Tensor,
    loader: DataLoader,
) -> float:
    model.eval()
    ys, preds = [], []
    for exog, nidx, y in loader:
        preds.append(model(exog, nidx, node_features).detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    return float(mean_absolute_error(np.concatenate(ys), np.concatenate(preds))) if ys else float("inf")


@torch.no_grad()
def _predict(
    model: GSLGraphRegressor,
    node_features: torch.Tensor,
    loader: DataLoader,
) -> np.ndarray:
    model.eval()
    preds = []
    for exog, nidx, _ in loader:
        preds.append(model(exog, nidx, node_features).detach().cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


def _train(
    model: GSLGraphRegressor,
    node_features: torch.Tensor,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    args: argparse.Namespace,
) -> GSLGraphRegressor:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.L1Loss()
    best_state, best_valid, patience_left = None, float("inf"), args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for exog, nidx, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(exog, nidx, node_features), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = _evaluate_loader(model, node_features, valid_loader)
        print(f"  epoch={epoch}  train_l1={np.mean(losses):.6f}  valid_mae={val:.6f}")
        if val < best_valid:
            best_valid = val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="GSL (Graph Structure Learning) P1 benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--split-prefix", default="p1")
    parser.add_argument("--graph", default="g_all_nosite",
                        help="Candidate graph for GSL (use a large k, e.g. k=20)")
    parser.add_argument("--k", type=int, default=20,
                        help="k-NN candidate edges fed to the GSL scorer")
    parser.add_argument("--gnn-arch", default="sage", choices=["sage", "gat", "gin"])
    parser.add_argument("--node-feature-set", default="semantic", choices=["semantic", "all"])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--gsl-hidden", type=int, default=32,
                        help="Hidden size of the GSL edge scorer MLP")
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--edge-aware", action="store_true", default=True)
    parser.add_argument("--distance-weighted", action="store_true", default=True)
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--train-neighbor-only", action="store_true", default=True)
    parser.add_argument("--reliability-gate", action="store_true", default=False)
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--train-end", default="2016-11-01")
    parser.add_argument("--valid-start", default="2016-11-01")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--max-train-rows", type=int, default=240_000)
    parser.add_argument("--max-valid-rows", type=int, default=60_000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pfx = args.split_prefix

    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"GSL  graph={args.graph}_k{args.k}  seed={seed}  prefix={pfx}")
        print(f"{'='*60}")
        torch.manual_seed(seed)
        np.random.seed(seed)

        # ── Load data ──────────────────────────────────────────────────────
        train_split = read_split("train", pfx)
        valid_split = read_split("valid", pfx)
        test_split  = read_split("test",  pfx)
        train_buildings = train_split["building_id"].tolist()
        valid_buildings = valid_split["building_id"].tolist()
        test_buildings  = test_split["building_id"].tolist()
        all_buildings   = sorted(set(train_buildings + valid_buildings + test_buildings))

        metadata = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
        metadata = metadata[metadata["building_id"].isin(all_buildings)].copy()

        node_features, node_index = build_node_features(
            metadata, set(train_buildings), args.node_feature_set, None
        )
        src, dst, degree, edge_weight, edge_attr = load_graph_tensors(
            args.graph, args.k, node_index, set(train_buildings),
            args.train_neighbor_only, args.distance_weighted, args.tau,
            metadata, None,
        )
        reliability = load_reliability(args.graph, args.k, metadata, node_index)

        electricity = read_electricity(all_buildings, args.sample_every_hours)
        frame = make_frame(electricity, all_buildings, metadata)

        train_end_ts  = pd.Timestamp(args.train_end)
        valid_start_ts = pd.Timestamp(args.valid_start)
        test_start_ts  = pd.Timestamp(args.test_start)

        train_df = frame[
            frame["building_id"].isin(train_buildings) & (frame["timestamp"] < train_end_ts)
        ].copy()
        valid_df = frame[
            frame["building_id"].isin(valid_buildings)
            & (frame["timestamp"] >= valid_start_ts)
            & (frame["timestamp"] < test_start_ts)
        ].copy()
        test_df = frame[
            frame["building_id"].isin(test_buildings)
            & (frame["timestamp"] >= test_start_ts)
        ].copy()

        mean, std = fit_exog_stats(train_df)
        train_sampled = sample_frame(train_df, args.max_train_rows, seed)
        valid_sampled = sample_frame(valid_df, args.max_valid_rows, seed)

        train_exog, train_nidx, train_y, _   = frame_to_arrays(train_sampled, node_index, mean, std)
        valid_exog, valid_nidx, valid_y, _   = frame_to_arrays(valid_sampled, node_index, mean, std)
        test_exog,  test_nidx,  test_y, bids = frame_to_arrays(test_df,      node_index, mean, std)

        train_loader = DataLoader(
            RowDataset(train_exog, train_nidx, train_y),
            batch_size=args.batch_size, shuffle=True,
        )
        valid_loader = DataLoader(
            RowDataset(valid_exog, valid_nidx, valid_y),
            batch_size=args.batch_size, shuffle=False,
        )
        test_loader = DataLoader(
            RowDataset(test_exog, test_nidx, test_y),
            batch_size=args.batch_size, shuffle=False,
        )

        print(f"Edges in candidate graph: {len(src)}")
        print(f"Node feature dim: {node_features.shape[1]}")

        # ── Build and train GSL model ──────────────────────────────────────
        model = GSLGraphRegressor(
            n_exog_features=len(EXOG_COLS),
            n_node_features=node_features.shape[1],
            src=src, dst=dst, degree=degree,
            edge_weight=edge_weight, edge_attr=edge_attr,
            reliability=reliability,
            hidden=args.hidden,
            graph_layers=args.graph_layers,
            dropout=args.dropout,
            reliability_gate=args.reliability_gate,
            edge_aware=args.edge_aware,
            gnn_arch=args.gnn_arch,
            gsl_hidden=args.gsl_hidden,
        )
        n_params = sum(p.numel() for p in model.parameters())
        n_gsl    = sum(p.numel() for p in model.gsl_scorer.parameters())
        print(f"Total params: {n_params:,}  (GSL scorer: {n_gsl:,})")

        model = _train(model, node_features, train_loader, valid_loader, args)
        pred = _predict(model, node_features, test_loader)

        # ── Save learned edge score distribution ───────────────────────────
        with torch.no_grad():
            model.eval()
            gsl_input = torch.cat(
                [node_features[src], node_features[dst], edge_attr], dim=-1
            )
            learned_scores = model.gsl_scorer(gsl_input).squeeze(-1).cpu().numpy()
        score_stats = {
            "seed": seed,
            "n_edges": len(learned_scores),
            "mean": float(learned_scores.mean()),
            "std": float(learned_scores.std()),
            "min": float(learned_scores.min()),
            "p10": float(np.percentile(learned_scores, 10)),
            "p25": float(np.percentile(learned_scores, 25)),
            "median": float(np.median(learned_scores)),
            "p75": float(np.percentile(learned_scores, 75)),
            "p90": float(np.percentile(learned_scores, 90)),
            "max": float(learned_scores.max()),
            "frac_near_zero": float((learned_scores < 0.1).mean()),
            "frac_near_one":  float((learned_scores > 0.9).mean()),
        }
        print(f"\n--- GSL edge score distribution (seed={seed}) ---")
        print(f"  mean={score_stats['mean']:.4f}  std={score_stats['std']:.4f}"
              f"  median={score_stats['median']:.4f}")
        print(f"  [p10={score_stats['p10']:.4f}  p25={score_stats['p25']:.4f}"
              f"  p75={score_stats['p75']:.4f}  p90={score_stats['p90']:.4f}]")
        print(f"  frac<0.1={score_stats['frac_near_zero']:.3f}"
              f"  frac>0.9={score_stats['frac_near_one']:.3f}")
        np.save(TABLES_DIR / f"gsl_edge_scores_seed{seed}.npy", learned_scores)
        pd.DataFrame([score_stats]).to_csv(
            TABLES_DIR / f"gsl_edge_score_stats_seed{seed}.csv", index=False
        )

        # ── Compute and save results ───────────────────────────────────────
        predictions = pd.DataFrame({
            "building_id": bids,
            "target": test_y,
            "prediction": pred,
        })

        # Compare against MLP baseline file if it exists
        baseline_path = (
            TABLES_DIR /
            f"metrics_by_building_metadata_graph_{pfx}_metadata_mlp_g_self_k5"
            f"_{args.node_feature_set}_h64_d0.1_sample{args.sample_every_hours}h_seed{seed}.csv"
        )

        per_building = per_building_metrics(predictions, "gsl_graphsage", args.graph, args.k, baseline_path)
        summary = summarize(per_building)

        suffix = (
            f"gsl_{args.gnn_arch}_{args.graph}_k{args.k}_{args.node_feature_set}"
            f"_h{args.hidden}_gslh{args.gsl_hidden}"
            f"_d{args.dropout:g}_sample{args.sample_every_hours}h_seed{seed}"
            f"_gl{args.graph_layers}"
        )
        if args.train_neighbor_only:
            suffix += "_trainonly"
        if args.distance_weighted:
            suffix += f"_dw_tau{args.tau:g}"
        if args.edge_aware:
            suffix += "_edgeaware"

        predictions.to_csv(TABLES_DIR / f"predictions_gsl_{pfx}_{suffix}.csv", index=False)
        per_building.to_csv(TABLES_DIR / f"metrics_by_building_gsl_{pfx}_{suffix}.csv", index=False)
        summary.to_csv(TABLES_DIR / f"baseline_gsl_{pfx}_{suffix}.csv", index=False)

        print(f"\n--- Results: seed={seed} ---")
        print(summary.to_string(index=False))

        # Report GNN-vs-MLP comparison if baseline exists
        if "relative_improvement" in per_building.columns and per_building["relative_improvement"].notna().any():
            wins = (per_building["negative_transfer"] == False).mean()
            ri   = per_building["relative_improvement"].mean()
            print(f"GSL wins on {wins*100:.1f}% of buildings  |  mean RI = {ri*100:+.1f}%")
        print(f"\nSaved results with suffix: {suffix}")


if __name__ == "__main__":
    main()
