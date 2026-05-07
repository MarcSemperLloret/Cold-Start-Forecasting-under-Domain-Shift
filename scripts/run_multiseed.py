"""Runner for additional seeds of MLP and edge-aware GNN.

Checks which seeds are already done (by looking for output files) and runs
only the missing ones. Skips completed seeds unless --force is passed.

Usage (from project root):
    python scripts/run_multiseed.py
    python scripts/run_multiseed.py --seeds 0 99
    python scripts/run_multiseed.py --seeds 0 99 --dry-run
    python scripts/run_multiseed.py --seeds 42 7 123 0 99 --force  # re-run all
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
TABLES_DIR = PROJECT_DIR / "results" / "tables"

PYTHON = sys.executable
MODEL_SCRIPT = str(SRC_DIR / "models" / "metadata_graph_p1.py")

MLP_BASE_ARGS = [
    PYTHON, MODEL_SCRIPT,
    "--variant", "metadata_mlp",
    "--graph", "g_self",
    "--k", "5",
    "--node-feature-set", "semantic",
    "--hidden", "64",
    "--dropout", "0.10",
    "--graph-layers", "0",
    "--sample-every-hours", "12",
    "--epochs", "12",
    "--patience", "3",
    "--max-train-rows", "240000",
    "--max-valid-rows", "60000",
]

GNN_BASE_ARGS = [
    PYTHON, MODEL_SCRIPT,
    "--variant", "graphsage",
    "--graph", "g_all_nosite",
    "--k", "10",
    "--node-feature-set", "semantic",
    "--hidden", "128",
    "--dropout", "0.20",
    "--graph-layers", "2",
    "--edge-aware",
    "--train-neighbor-only",
    "--distance-weighted",
    "--tau", "0.20",
    "--sample-every-hours", "12",
    "--epochs", "12",
    "--patience", "3",
    "--max-train-rows", "240000",
    "--max-valid-rows", "60000",
]


def find_output(seed: int, model_type: str) -> Path | None:
    """Return first matching metrics file for this seed, or None."""
    if model_type == "mlp":
        patterns = [
            f"metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_sample12h_seed{seed}.csv",
            f"metrics_by_building_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_h64_d0.1_sample12h_seed{seed}.csv",
        ]
    else:
        patterns = [
            f"metrics_by_building_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
            f"metrics_by_building_metadata_graph_p1_graphsage_g_all_nosite_k10_semantic_h128_d0.2_sample12h_seed{seed}_gl2_rg0_trainonly_dw_tau0.2_edgeaware.csv",
        ]
    for pat in patterns:
        p = TABLES_DIR / pat
        if p.exists():
            return p
    return None


def run(cmd: list[str], seed: int, label: str, dry_run: bool) -> bool:
    full = cmd + ["--seed", str(seed)]
    display = " ".join(full[-8:])
    print(f"\n[{label} seed={seed}] {'DRY-RUN ' if dry_run else ''}...{display}")
    if dry_run:
        return True
    result = subprocess.run(full, cwd=str(PROJECT_DIR))
    if result.returncode != 0:
        print(f"  ERROR: exit code {result.returncode}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 99])
    parser.add_argument("--variants", nargs="+", default=["mlp", "gnn"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if output file exists")
    args = parser.parse_args()

    for seed in args.seeds:
        if "mlp" in args.variants:
            existing = find_output(seed, "mlp")
            if existing and not args.force:
                print(f"[MLP seed={seed}] already done ({existing.name}), skipping")
            else:
                run(MLP_BASE_ARGS, seed, "MLP", args.dry_run)

        if "gnn" in args.variants:
            existing = find_output(seed, "gnn")
            if existing and not args.force:
                print(f"[GNN seed={seed}] already done ({existing.name}), skipping")
            else:
                run(GNN_BASE_ARGS, seed, "GNN", args.dry_run)

    print("\nDone. Run diagnostic_transfer.py to analyse results across seeds.")


if __name__ == "__main__":
    main()
