from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
SEEDS = [0, 7, 42, 99, 123]


def first_existing(patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(glob.glob(str(TABLES_DIR / pattern)))
        if matches:
            return Path(matches[0])
    return None


def summary_file(model: str, seed: int) -> Path | None:
    if model == "MLP":
        return first_existing(
            [
                f"baseline_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_sample12h_seed{seed}.csv",
                f"baseline_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_h64_d0.1_sample12h_seed{seed}.csv",
            ]
        )
    if model == "GraphSAGE":
        return first_existing(
            [
                f"baseline_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
                f"baseline_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_h128_d0.2_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
            ]
        )
    if model == "GAT":
        return first_existing(
            [
                f"baseline_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_h64_d0.1_sample12h_seed{seed}_gat_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
            ]
        )
    if model == "GIN":
        return first_existing(
            [
                f"baseline_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_h64_d0.1_sample12h_seed{seed}_gin_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
            ]
        )
    raise ValueError(model)


def metrics_file(model: str, seed: int) -> Path | None:
    path = summary_file(model, seed)
    if path is None:
        return None
    return TABLES_DIR / path.name.replace("baseline_", "metrics_by_building_")


def collect() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    relative_rows = []
    for model in ["MLP", "GraphSAGE", "GAT", "GIN"]:
        for seed in SEEDS:
            path = summary_file(model, seed)
            if path is None:
                continue
            frame = pd.read_csv(path)
            row = frame.iloc[0].to_dict()
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "macro_mae": float(row["macro_mae"]),
                    "macro_rmse": float(row["macro_rmse"]),
                    "median_mae": float(row["median_mae"]),
                    "p90_mae": float(row["p90_mae"]),
                    "summary_file": path.name,
                }
            )

    by_seed = pd.DataFrame(rows)
    for model in ["GraphSAGE", "GAT", "GIN"]:
        for seed in SEEDS:
            model_path = metrics_file(model, seed)
            mlp_path = metrics_file("MLP", seed)
            if model_path is None or mlp_path is None or not model_path.exists() or not mlp_path.exists():
                continue
            model_metrics = pd.read_csv(model_path)[["building_id", "mae"]].rename(columns={"mae": "model_mae"})
            mlp_metrics = pd.read_csv(mlp_path)[["building_id", "mae"]].rename(columns={"mae": "mlp_mae"})
            merged = model_metrics.merge(mlp_metrics, on="building_id", how="inner")
            merged["relative_improvement"] = (merged["mlp_mae"] - merged["model_mae"]) / merged["mlp_mae"]
            relative_rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "n_buildings": int(len(merged)),
                    "wins_pct": float((merged["model_mae"] < merged["mlp_mae"]).mean()),
                    "mean_relative_improvement": float(merged["relative_improvement"].mean()),
                    "median_relative_improvement": float(merged["relative_improvement"].median()),
                }
            )
    return by_seed, pd.DataFrame(relative_rows)


def main() -> None:
    by_seed, relative = collect()
    aggregate = (
        by_seed.groupby("model", as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            macro_mae_mean=("macro_mae", "mean"),
            macro_mae_std=("macro_mae", "std"),
            median_mae_mean=("median_mae", "mean"),
            p90_mae_mean=("p90_mae", "mean"),
        )
        .sort_values("macro_mae_mean")
    )
    relative_agg = (
        relative.groupby("model", as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            wins_pct_mean=("wins_pct", "mean"),
            mean_ri_mean=("mean_relative_improvement", "mean"),
            median_ri_mean=("median_relative_improvement", "mean"),
        )
        .sort_values("model")
    )
    by_seed.to_csv(TABLES_DIR / "gnn_architecture_comparison_by_seed.csv", index=False)
    aggregate.to_csv(TABLES_DIR / "gnn_architecture_comparison_summary.csv", index=False)
    relative.to_csv(TABLES_DIR / "gnn_architecture_relative_by_seed.csv", index=False)
    relative_agg.to_csv(TABLES_DIR / "gnn_architecture_relative_summary.csv", index=False)
    print("Per-seed:")
    print(by_seed.to_string(index=False))
    print("\nAggregate:")
    print(aggregate.to_string(index=False))
    print("\nRelative to same-seed MLP:")
    print(relative_agg.to_string(index=False))


if __name__ == "__main__":
    main()
