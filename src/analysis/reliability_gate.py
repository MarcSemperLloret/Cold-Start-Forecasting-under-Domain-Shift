"""
Reliability-gated graph prior analysis.

This script evaluates a deployment rule for day-zero cold-start forecasting:
use the metadata graph only when a validation-selected reliability score says
the graph neighborhood is trustworthy; otherwise fall back to the metadata MLP.

The rule uses only metadata, graph topology, and train/valid/test split
membership. It does not use test targets to select thresholds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
GRAPHS_DIR = PROCESSED_DIR / "graphs"


def _first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of the candidate files exists:\n" + "\n".join(str(p) for p in paths))


def _prediction_path(
    prefix: str,
    model: str,
    seed: int,
    graph: str = "g_all_nosite",
    k: int = 10,
    feature_set: str = "semantic",
    sample_hours: int = 12,
    hidden: int = 128,
    dropout: float = 0.2,
) -> Path:
    if model == "mlp":
        return _first_existing(
            [
                TABLES_DIR
                / (
                    f"valid_predictions_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_h{hidden}_d{dropout:g}_sample{sample_hours}h_seed{seed}.csv"
                ),
                TABLES_DIR
                / (
                    f"valid_predictions_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_sample{sample_hours}h_seed{seed}.csv"
                ),
                TABLES_DIR
                / (
                    f"valid_predictions_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_h64_d0.1_sample{sample_hours}h_seed{seed}.csv"
                ),
            ]
        )
    if model == "gnn":
        return _first_existing(
            [
                TABLES_DIR
                / (
                    f"valid_predictions_metadata_graph_{prefix}_graphsage_{graph}_k{k}_{feature_set}"
                    f"_h{hidden}_d{dropout:g}_sample{sample_hours}h_seed{seed}"
                    "_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv"
                ),
                TABLES_DIR
                / (
                    f"valid_predictions_metadata_graph_{prefix}_graphsage_{graph}_k{k}_{feature_set}"
                    f"_sample{sample_hours}h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv"
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model}")


def _metric_path(
    prefix: str,
    model: str,
    seed: int,
    graph: str = "g_all_nosite",
    k: int = 10,
    feature_set: str = "semantic",
    sample_hours: int = 12,
    hidden: int = 128,
    dropout: float = 0.2,
) -> Path:
    if model == "mlp":
        return _first_existing(
            [
                TABLES_DIR
                / (
                    f"metrics_by_building_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_h{hidden}_d{dropout:g}_sample{sample_hours}h_seed{seed}.csv"
                ),
                TABLES_DIR
                / (
                    f"metrics_by_building_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_sample{sample_hours}h_seed{seed}.csv"
                ),
                TABLES_DIR
                / (
                    f"metrics_by_building_metadata_graph_{prefix}_metadata_mlp_g_self_k5_{feature_set}"
                    f"_h64_d0.1_sample{sample_hours}h_seed{seed}.csv"
                ),
            ]
        )
    if model == "gnn":
        return _first_existing(
            [
                TABLES_DIR
                / (
                    f"metrics_by_building_metadata_graph_{prefix}_graphsage_{graph}_k{k}_{feature_set}"
                    f"_h{hidden}_d{dropout:g}_sample{sample_hours}h_seed{seed}"
                    "_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv"
                ),
                TABLES_DIR
                / (
                    f"metrics_by_building_metadata_graph_{prefix}_graphsage_{graph}_k{k}_{feature_set}"
                    f"_sample{sample_hours}h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv"
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model}")


def _per_building_mae_from_predictions(path: Path, prefix: str, model: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["abs_error"] = (df["target"] - df["prediction"]).abs()
    out = (
        df.groupby("building_id", as_index=False)["abs_error"]
        .mean()
        .rename(columns={"abs_error": f"{model}_mae"})
    )
    out["split_eval"] = "valid"
    out["seed"] = seed
    out["prefix"] = prefix
    return out


def _load_valid_pair(prefix: str, seed: int, args: argparse.Namespace) -> pd.DataFrame:
    mlp = _per_building_mae_from_predictions(
        _prediction_path(prefix, "mlp", seed, args.graph, args.k, args.feature_set, args.sample_every_hours),
        prefix,
        "mlp",
        seed,
    )
    gnn = _per_building_mae_from_predictions(
        _prediction_path(prefix, "gnn", seed, args.graph, args.k, args.feature_set, args.sample_every_hours),
        prefix,
        "gnn",
        seed,
    )
    return mlp.merge(gnn[["building_id", "gnn_mae"]], on="building_id", how="inner")


def _load_test_pair(prefix: str, seed: int, args: argparse.Namespace) -> pd.DataFrame:
    mlp = pd.read_csv(_metric_path(prefix, "mlp", seed, args.graph, args.k, args.feature_set, args.sample_every_hours))
    gnn = pd.read_csv(_metric_path(prefix, "gnn", seed, args.graph, args.k, args.feature_set, args.sample_every_hours))
    out = mlp[["building_id", "mae"]].rename(columns={"mae": "mlp_mae"}).merge(
        gnn[["building_id", "mae"]].rename(columns={"mae": "gnn_mae"}),
        on="building_id",
        how="inner",
    )
    out["split_eval"] = "test"
    out["seed"] = seed
    out["prefix"] = prefix
    return out


def _build_reliability_features(graph: str, k: int) -> pd.DataFrame:
    meta = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    edges = pd.read_csv(GRAPHS_DIR / f"{graph}_k{k}_edges.csv")
    meta_small = meta[["building_id", "site_id", "primaryspaceusage", "split"]].copy()
    source_meta = meta_small.rename(
        columns={
            "building_id": "source",
            "site_id": "source_site",
            "primaryspaceusage": "source_use",
            "split": "source_split",
        }
    )
    target_meta = meta_small.rename(
        columns={
            "building_id": "target",
            "site_id": "target_site",
            "primaryspaceusage": "target_use",
            "split": "target_split",
        }
    )
    e = edges.merge(source_meta, on="source", how="left").merge(target_meta, on="target", how="left")
    e_train = e[e["source_split"] == "train"].copy()
    e_train["same_site"] = e_train["source_site"] == e_train["target_site"]
    e_train["same_use"] = e_train["source_use"] == e_train["target_use"]
    e_train["inv_distance"] = 1.0 / (e_train["distance"].astype(float) + 1e-6)

    agg = (
        e_train.groupby("target")
        .agg(
            train_neighbor_count=("source", "count"),
            mean_distance=("distance", "mean"),
            min_distance=("distance", "min"),
            mean_inv_distance=("inv_distance", "mean"),
            same_site_ratio=("same_site", "mean"),
            same_use_ratio=("same_use", "mean"),
        )
        .reset_index()
        .rename(columns={"target": "building_id"})
    )

    train = meta_small[meta_small["split"] == "train"]
    site_counts = train.groupby("site_id").size().rename("train_site_count")
    use_counts = train.groupby("primaryspaceusage").size().rename("train_use_count")
    site_use_counts = (
        train.groupby(["site_id", "primaryspaceusage"]).size().rename("train_site_use_count")
    )

    out = meta_small.merge(agg, on="building_id", how="left")
    out = out.merge(site_counts, on="site_id", how="left")
    out = out.merge(use_counts, on="primaryspaceusage", how="left")
    out = out.merge(site_use_counts, on=["site_id", "primaryspaceusage"], how="left")

    fill_zero = [
        "train_neighbor_count",
        "mean_inv_distance",
        "same_site_ratio",
        "same_use_ratio",
        "train_site_count",
        "train_use_count",
        "train_site_use_count",
    ]
    out[fill_zero] = out[fill_zero].fillna(0)
    out["mean_distance"] = out["mean_distance"].fillna(out["mean_distance"].max())
    out["min_distance"] = out["min_distance"].fillna(out["min_distance"].max())

    score_cols = [
        "train_neighbor_count",
        "mean_inv_distance",
        "same_site_ratio",
        "same_use_ratio",
        "train_site_count",
        "train_site_use_count",
    ]
    score_frame = out[score_cols].copy()
    score_frame["train_neighbor_count"] = np.log1p(score_frame["train_neighbor_count"])
    score_frame["train_site_count"] = np.log1p(score_frame["train_site_count"])
    score_frame["train_site_use_count"] = np.log1p(score_frame["train_site_use_count"])
    z = (score_frame - score_frame.mean()) / score_frame.std(ddof=0).replace(0, 1)
    out["reliability_score"] = z.mean(axis=1)
    return out


def _select_threshold(valid: pd.DataFrame) -> tuple[float, float]:
    scores = np.sort(valid["reliability_score"].dropna().unique())
    thresholds = np.r_[-np.inf, scores, np.inf]
    best_threshold = np.inf
    best_mae = float(valid["mlp_mae"].mean())
    for threshold in thresholds:
        use_graph = valid["reliability_score"] >= threshold
        mae = np.where(use_graph, valid["gnn_mae"], valid["mlp_mae"]).mean()
        if mae < best_mae - 1e-12:
            best_mae = float(mae)
            best_threshold = float(threshold)
    return best_threshold, best_mae


def _evaluate(test: pd.DataFrame, threshold: float) -> dict:
    use_graph = test["reliability_score"] >= threshold
    selector_mae = np.where(use_graph, test["gnn_mae"], test["mlp_mae"])
    oracle_mae = np.minimum(test["gnn_mae"], test["mlp_mae"])
    random_mae = 0.5 * test["gnn_mae"] + 0.5 * test["mlp_mae"]
    return {
        "mlp_mae": float(test["mlp_mae"].mean()),
        "gnn_mae": float(test["gnn_mae"].mean()),
        "selector_mae": float(selector_mae.mean()),
        "oracle_mae": float(oracle_mae.mean()),
        "random_expected_mae": float(random_mae.mean()),
        "selector_graph_usage": float(use_graph.mean()),
        "selector_ntr_vs_mlp": float((selector_mae > test["mlp_mae"]).mean()),
        "gnn_ntr_vs_mlp": float((test["gnn_mae"] > test["mlp_mae"]).mean()),
        "selector_regret_vs_oracle": float(selector_mae.mean() - oracle_mae.mean()),
        "oracle_graph_usage": float((test["gnn_mae"] < test["mlp_mae"]).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-prefix", default="p1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 7, 42, 99, 123])
    parser.add_argument("--graph", default="g_all_nosite")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--feature-set", default="semantic")
    parser.add_argument("--sample-every-hours", type=int, default=12)
    parser.add_argument("--validation-seed", type=int, default=42)
    args = parser.parse_args()

    features = _build_reliability_features(args.graph, args.k)
    rows = []
    per_building_rows = []

    valid = _load_valid_pair(args.split_prefix, args.validation_seed, args).merge(
        features[["building_id", "reliability_score"]],
        on="building_id",
        how="left",
    )
    threshold, valid_mae = _select_threshold(valid)
    valid_mlp_mae = float(valid["mlp_mae"].mean())
    valid_gnn_mae = float(valid["gnn_mae"].mean())

    for seed in args.seeds:
        test = _load_test_pair(args.split_prefix, seed, args).merge(
            features[["building_id", "reliability_score"]],
            on="building_id",
            how="left",
        )
        metrics = _evaluate(test, threshold)
        metrics.update(
            {
                "seed": seed,
                "threshold": threshold,
                "valid_selector_mae": valid_mae,
                "valid_mlp_mae": valid_mlp_mae,
                "valid_gnn_mae": valid_gnn_mae,
                "validation_seed": args.validation_seed,
            }
        )
        rows.append(metrics)

        use_graph = test["reliability_score"] >= threshold
        test_out = test.copy()
        test_out["threshold"] = threshold
        test_out["selector_uses_graph"] = use_graph
        test_out["selector_mae"] = np.where(use_graph, test_out["gnn_mae"], test_out["mlp_mae"])
        per_building_rows.append(test_out)

    by_seed = pd.DataFrame(rows)
    per_building = pd.concat(per_building_rows, ignore_index=True)

    summary_rows = []
    for method, col in [
        ("Metadata MLP", "mlp_mae"),
        ("GraphSAGE", "gnn_mae"),
        ("Reliability gate", "selector_mae"),
        ("Random selector expected", "random_expected_mae"),
        ("Oracle selector", "oracle_mae"),
    ]:
        values = by_seed[col]
        summary_rows.append(
            {
                "method": method,
                "macro_mae_mean": values.mean(),
                "macro_mae_std": values.std(ddof=1),
                "graph_usage_mean": (
                    by_seed["selector_graph_usage"].mean()
                    if method == "Reliability gate"
                    else by_seed["oracle_graph_usage"].mean()
                    if method == "Oracle selector"
                    else 1.0
                    if method == "GraphSAGE"
                    else 0.5
                    if method == "Random selector expected"
                    else 0.0
                ),
                "ntr_vs_mlp_mean": (
                    by_seed["selector_ntr_vs_mlp"].mean()
                    if method == "Reliability gate"
                    else by_seed["gnn_ntr_vs_mlp"].mean()
                    if method == "GraphSAGE"
                    else np.nan
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(TABLES_DIR / f"reliability_gate_by_seed_{args.split_prefix}.csv", index=False)
    per_building.to_csv(TABLES_DIR / f"reliability_gate_by_building_{args.split_prefix}.csv", index=False)
    summary.to_csv(TABLES_DIR / f"reliability_gate_summary_{args.split_prefix}.csv", index=False)

    print("\nBy seed")
    print(by_seed.to_string(index=False))
    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
