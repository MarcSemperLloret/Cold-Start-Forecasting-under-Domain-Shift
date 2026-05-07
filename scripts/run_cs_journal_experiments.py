"""
Runner for all CS-journal-level experiments.

Executes the three new contributions in order:
  1. GSL  (Graph Structure Learning)        -- src/models/gsl_p1.py
  2. Conditional subgroup analysis          -- src/analysis/conditional_analysis.py
  3. Graph information upper bound          -- src/analysis/graph_information_bound.py

Usage:
    # Run everything
    python scripts/run_cs_journal_experiments.py

    # Run only specific modules
    python scripts/run_cs_journal_experiments.py --only gsl
    python scripts/run_cs_journal_experiments.py --only conditional bound

    # Quick smoke-test with one seed, one epoch
    python scripts/run_cs_journal_experiments.py --quick
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"


def run(cmd: list[str], label: str) -> bool:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    result = subprocess.run(cmd, cwd=str(PROJECT_DIR))
    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED (exit {result.returncode})"
    print(f"\n  [{label}] {status}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CS-journal-level experiments")
    parser.add_argument(
        "--only", nargs="+",
        choices=["gsl", "conditional", "bound"],
        default=["gsl", "conditional", "bound"],
        help="Which experiments to run",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 7, 123],
        help="Seeds for GSL experiment",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke-test mode: 1 seed, 3 epochs, small model",
    )
    parser.add_argument("--split-prefix", default="p1")
    args = parser.parse_args()

    py = sys.executable
    pfx = args.split_prefix
    seeds = ["42"] if args.quick else [str(s) for s in args.seeds]

    results = {}

    # ── 1. Graph Structure Learning ────────────────────────────────────────
    if "gsl" in args.only:
        cmd = [
            py, str(SRC_DIR / "models" / "gsl_p1.py"),
            "--seeds", *seeds,
            "--split-prefix", pfx,
            "--graph", "g_all_nosite",
            "--k", "20",        # dense candidate graph for GSL
            "--hidden", "128" if not args.quick else "32",
            "--gsl-hidden", "32" if not args.quick else "16",
            "--graph-layers", "2",
            "--epochs", "12" if not args.quick else "3",
            "--patience", "3",
            "--edge-aware",
            "--distance-weighted",
            "--train-neighbor-only",
        ]
        results["gsl"] = run(cmd, "GSL — Graph Structure Learning")

    # ── 2. Conditional subgroup analysis ──────────────────────────────────
    if "conditional" in args.only:
        cmd = [
            py, str(SRC_DIR / "analysis" / "conditional_analysis.py"),
            "--split-prefix", pfx,
            "--seeds", *["42", "7", "123", "0", "99"],
        ]
        results["conditional"] = run(cmd, "Conditional subgroup analysis")

    # ── 3. Graph information upper bound ──────────────────────────────────
    if "bound" in args.only:
        cmd = [
            py, str(SRC_DIR / "analysis" / "graph_information_bound.py"),
            "--split-prefix", pfx,
            "--graphs", "g_all_nosite", "g_semantic", "g_site",
            "--k-values", "5", "10", "20",
        ]
        results["bound"] = run(cmd, "Graph information upper bound")

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    for exp, ok in results.items():
        status = "[OK]" if ok else "[FAILED]"
        print(f"  {exp:<20} {status}")

    all_ok = all(results.values())
    if not all_ok:
        print("\n  Some experiments failed. Check output above.")
        sys.exit(1)

    print(f"""
  All experiments complete.  Results written to:
    results/tables/baseline_gsl_p1_*.csv
    results/tables/metrics_by_building_gsl_p1_*.csv
    results/tables/conditional_analysis_p1.csv
    results/tables/conditional_summary_p1.csv
    results/tables/graph_info_bound_p1.csv
    results/tables/graph_info_mi_p1.csv

  To incorporate into paper:
    - GSL results → compare macro_mae against baseline_metadata_graph_p1_*.csv
    - Conditional analysis → Section 6 (Diagnostic Analysis) or new Table 5
    - Information bound → Section 6 theoretical sidebar or Appendix
""")


if __name__ == "__main__":
    main()
