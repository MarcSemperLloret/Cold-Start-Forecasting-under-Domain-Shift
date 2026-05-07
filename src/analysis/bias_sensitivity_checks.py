from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def main() -> None:
    bias = pd.read_csv(TABLES_DIR / "bias_per_building.csv")
    meta = pd.read_csv(PROCESSED_DIR / "graph_metadata_features.csv")
    cols = [
        "building_id",
        "sqm",
        "log_sqm",
        "yearbuilt",
        "numberoffloors",
        "missing_ratio",
        "primaryspaceusage",
        "site_id",
    ]
    df = bias.merge(meta[cols], on="building_id", how="left")

    rows = []
    for seed, grp in df.groupby("seed"):
        for feature in ["sqm", "log_sqm", "yearbuilt", "numberoffloors", "missing_ratio"]:
            sub = grp[[feature, "oracle_bias", "oracle_bias_abs", "bias_fraction"]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 20:
                continue
            for target in ["oracle_bias", "oracle_bias_abs", "bias_fraction"]:
                rho, p = spearmanr(sub[feature], sub[target])
                rows.append(
                    {
                        "seed": seed,
                        "feature": feature,
                        "target": target,
                        "n": len(sub),
                        "spearman_rho": float(rho),
                        "pvalue": float(p),
                    }
                )

        # How much variance is within primary use?
        valid = grp.dropna(subset=["oracle_bias", "primaryspaceusage"])
        total_var = float(valid["oracle_bias"].var(ddof=0))
        if total_var > 0:
            group_means = valid.groupby("primaryspaceusage")["oracle_bias"].transform("mean")
            between_var = float(group_means.var(ddof=0))
            rows.append(
                {
                    "seed": seed,
                    "feature": "primaryspaceusage",
                    "target": "oracle_bias_variance_between_use",
                    "n": len(valid),
                    "spearman_rho": between_var / total_var,
                    "pvalue": np.nan,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "bias_sensitivity_checks.csv", index=False)

    print("=== Bias sensitivity checks ===")
    print(
        out.groupby(["feature", "target"], as_index=False)
        .agg(
            rho_mean=("spearman_rho", "mean"),
            rho_std=("spearman_rho", "std"),
            p_median=("pvalue", "median"),
            n_seeds=("seed", "nunique"),
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
