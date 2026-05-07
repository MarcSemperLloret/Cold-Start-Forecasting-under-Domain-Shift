"""Compile the main benchmark comparison table for the paper.

Aggregates results across all baselines and protocols (P1/P2), producing
the comparison tables needed for the methods section and results section.

Output:
    results/tables/benchmark_coldstart_p1.csv   -- cold-start methods on P1
    results/tables/benchmark_fewshot_p1.csv     -- few-shot calibration curve P1
    results/tables/benchmark_fewshot_p2.csv     -- few-shot calibration curve P2
    results/tables/benchmark_combined.csv       -- single master table

Usage:
    python src/analysis/compile_benchmark_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TABLES_DIR = PROJECT_DIR / "results" / "tables"


def _mean_seeds(values: list[float]) -> tuple[float, float]:
    a = np.array(values)
    return float(np.mean(a)), float(np.std(a))


def load_coldstart_baselines() -> list[dict]:
    """Load all metadata-only cold-start baselines for P1.

    MLP and GNN cold-start (0-day) results are taken from fewshot_curve_p1.csv
    so that the cold-start benchmark table and the few-shot curve table share
    exactly the same numbers (same model, same seeds, same evaluation code).
    """
    rows = []

    # --- MLP and GNN at 0 days: authoritative source is fewshot_curve_p1.csv ---
    fewshot_path = TABLES_DIR / "fewshot_curve_p1.csv"
    if fewshot_path.exists():
        fs = pd.read_csv(fewshot_path)
        for variant, label in [("mlp", "Metadata MLP"), ("gnn", "Edge-aware GraphSAGE")]:
            sub = fs[(fs["variant"] == variant) & (fs["n_days"] == 0)]
            if sub.empty:
                continue
            maes = sub["macro_mae"].values
            mean, std = float(np.mean(maes)), float(np.std(maes))
            rows.append(dict(
                method=label,
                protocol="P1",
                n_days=0,
                macro_mae=mean,
                macro_mae_std=std,
                median_mae=float(sub["median_mae"].mean()),
                p90_mae=float(sub["p90_mae"].mean()),
                seeds=str(len(maes)),
                notes=f"mean±std over {len(maes)} seeds (fewshot_p1.py)",
            ))

    # --- LightGBM metadata-only ---
    p = TABLES_DIR / "baseline_lightgbm_regimes_p1_sample12h_semantic.csv"
    if p.exists():
        df = pd.read_csv(p)
        r = df[df["regime"] == "metadata_only"]
        if not r.empty:
            rows.append(dict(
                method="LightGBM (metadata)",
                protocol="P1",
                n_days=0,
                macro_mae=float(r["macro_mae"].iloc[0]),
                median_mae=float(r["median_mae"].iloc[0]),
                p90_mae=float(r["p90_mae"].iloc[0]),
                seeds="1",
                notes="tree baseline, semantic features",
            ))

    # --- Warm-start reference (naive daily with full history) ---
    p = TABLES_DIR / "baseline_naive_lightgbm_p1.csv"
    if p.exists():
        df = pd.read_csv(p)
        r = df[df["model"] == "naive_daily"]
        if not r.empty:
            rows.append(dict(
                method="Naive daily (warm-start ref.)",
                protocol="P1",
                n_days="inf",
                macro_mae=float(r["macro_mae"].iloc[0]),
                median_mae=None,
                p90_mae=None,
                seeds="1",
                notes="uses full history — not a cold-start method",
            ))

    return rows


def load_fewshot_curve(prefix: str) -> pd.DataFrame:
    """Load and aggregate few-shot calibration curve for given prefix (p1 or p2)."""
    p = TABLES_DIR / f"fewshot_curve_{prefix}.csv"
    if not p.exists():
        print(f"  Not found: {p}")
        return pd.DataFrame()

    df = pd.read_csv(p)

    # Aggregate over seeds: mean and std of macro_mae
    agg = (
        df.groupby(["variant", "n_days"])["macro_mae"]
        .agg(mean="mean", std="std", n_seeds="count")
        .reset_index()
    )
    agg["protocol"] = prefix.upper()
    agg = agg.rename(columns={"variant": "model", "mean": "macro_mae_mean", "std": "macro_mae_std"})
    return agg


def load_maml_curve(prefix: str) -> pd.DataFrame:
    """Load MAML vs bias comparison curve if available."""
    p = TABLES_DIR / f"maml_curve_{prefix}.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    agg = (
        df.groupby(["variant", "method", "n_days"])["macro_mae"]
        .agg(mean="mean", std="std", n_seeds="count")
        .reset_index()
    )
    agg["protocol"] = prefix.upper()
    return agg


def print_benchmark_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n{'='*60}")
    print(title)
    print('='*60)
    print(df.to_string(index=False))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # --- Cold-start comparison (P1) ---
    print("Building cold-start baseline comparison...")
    cold_rows = load_coldstart_baselines()
    cold_df = pd.DataFrame(cold_rows)
    if not cold_df.empty:
        cold_df = cold_df.sort_values("macro_mae")
        cold_df.to_csv(TABLES_DIR / "benchmark_coldstart_p1.csv", index=False)
        print_benchmark_table(
            cold_df[["method", "protocol", "n_days", "macro_mae", "seeds", "notes"]],
            "Cold-start baselines (P1, metadata-only regime)"
        )

    # --- Few-shot calibration curve P1 ---
    print("\nBuilding few-shot calibration curve (P1)...")
    fs_p1 = load_fewshot_curve("p1")
    if not fs_p1.empty:
        fs_p1.to_csv(TABLES_DIR / "benchmark_fewshot_p1.csv", index=False)
        print_benchmark_table(fs_p1, "Few-shot calibration curve (P1)")

    # --- Few-shot calibration curve P2 ---
    print("\nBuilding few-shot calibration curve (P2)...")
    fs_p2 = load_fewshot_curve("p2")
    if not fs_p2.empty:
        fs_p2.to_csv(TABLES_DIR / "benchmark_fewshot_p2.csv", index=False)
        print_benchmark_table(fs_p2, "Few-shot calibration curve (P2)")

    # --- MAML comparison (if available) ---
    print("\nChecking MAML results...")
    maml_p1 = load_maml_curve("p1")
    if not maml_p1.empty:
        maml_p1.to_csv(TABLES_DIR / "benchmark_maml_p1.csv", index=False)
        print_benchmark_table(maml_p1, "MAML vs bias correction (P1)")
    else:
        print("  MAML results not yet available — run maml_p1.py first.")

    # --- Summary: key numbers for paper ---
    print("\n" + "="*60)
    print("KEY NUMBERS FOR PAPER")
    print("="*60)

    if not fs_p1.empty:
        for model in ["mlp", "gnn"]:
            sub = fs_p1[fs_p1["model"] == model]
            if sub.empty:
                continue
            r0 = sub[sub["n_days"] == 0]
            r1 = sub[sub["n_days"] == 1]
            r30 = sub[sub["n_days"] == 30]
            if not r0.empty and not r1.empty:
                pct = (1 - r1["macro_mae_mean"].values[0] / r0["macro_mae_mean"].values[0]) * 100
                print(f"\n{model.upper()} (P1):")
                print(f"  Cold-start (0 days): {r0['macro_mae_mean'].values[0]:.4f} ± {r0['macro_mae_std'].values[0]:.4f}")
                print(f"  After 1 day:         {r1['macro_mae_mean'].values[0]:.4f} ± {r1['macro_mae_std'].values[0]:.4f}  ({pct:.1f}% reduction)")
                if not r30.empty:
                    print(f"  After 30 days:       {r30['macro_mae_mean'].values[0]:.4f} ± {r30['macro_mae_std'].values[0]:.4f}")

    if not fs_p2.empty:
        for model in ["mlp", "gnn"]:
            sub = fs_p2[fs_p2["model"] == model]
            if sub.empty:
                continue
            r0 = sub[sub["n_days"] == 0]
            r1 = sub[sub["n_days"] == 1]
            if not r0.empty and not r1.empty:
                pct = (1 - r1["macro_mae_mean"].values[0] / r0["macro_mae_mean"].values[0]) * 100
                print(f"\n{model.upper()} (P2):")
                print(f"  Cold-start (0 days): {r0['macro_mae_mean'].values[0]:.4f}")
                print(f"  After 1 day:         {r1['macro_mae_mean'].values[0]:.4f}  ({pct:.1f}% reduction)")

    print(f"\nWrote tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
