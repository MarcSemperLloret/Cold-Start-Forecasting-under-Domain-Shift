"""Bias decomposition analysis for the paper.

Directly addresses the claim: "cold-start error is dominated by building-specific
idiosyncratic bias that is not predictable from metadata or graph neighbors."

Three analyses:
  A. Oracle bias decomposition: how much of cold-start MAE is pure bias vs noise?
  B. Metadata predictability: can we predict oracle bias from building metadata? (R2)
  C. Within-site vs between-site variance: is bias site-specific or building-specific?

Usage:
    python src/analysis/bias_decomposition.py

Output:
    results/tables/bias_decomposition_summary.csv
    results/tables/bias_per_building.csv
    results/tables/bias_metadata_regression.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TABLES_DIR = PROJECT_DIR / "results" / "tables"
SPLITS_DIR = PROJECT_DIR / "results" / "splits"
DATA_DIR = PROJECT_DIR / "data" / "processed"

SEEDS = [42, 7, 123, 0, 99]
VARIANT = "mlp"

# MLP predictions filename patterns
PRED_PATTERNS = [
    "predictions_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_sample12h_seed{seed}.csv",
    "predictions_metadata_graph_p1_metadata_mlp_g_self_k5_semantic_h64_d0.1_sample12h_seed{seed}.csv",
]

METADATA_NUMERIC = [
    "log_sqm", "yearbuilt", "numberoffloors",
    "climate_airTemperature_mean", "climate_airTemperature_std",
    "climate_dewTemperature_mean", "climate_windSpeed_mean",
    "climate_seaLvlPressure_mean",
]

METADATA_CATEGORICAL = [
    "primaryspaceusage",
    "sub_primaryspaceusage",
    "industry",
    "subindustry",
    "site_id",
]


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    boot = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boot[i] = np.nanmean(sample)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def load_predictions(seed: int) -> pd.DataFrame | None:
    for pat in PRED_PATTERNS:
        p = TABLES_DIR / pat.format(seed=seed)
        if p.exists():
            df = pd.read_csv(p)
            df["seed"] = seed
            return df
    return None


def compute_oracle_bias(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-building oracle bias and decomposition."""
    rows = []
    for bid, grp in pred_df.groupby("building_id"):
        residuals = grp["target"] - grp["prediction"]
        oracle_bias = float(residuals.mean())
        raw_mae = float(residuals.abs().mean())
        corrected_mae = float((residuals - oracle_bias).abs().mean())
        seed = int(grp["seed"].iloc[0])
        rows.append(dict(
            building_id=bid,
            seed=seed,
            n=len(grp),
            oracle_bias=oracle_bias,
            oracle_bias_abs=abs(oracle_bias),
            raw_mae=raw_mae,
            corrected_mae=corrected_mae,
            # fraction of MAE explained by correcting oracle bias
            bias_fraction=1.0 - corrected_mae / raw_mae if raw_mae > 0 else 0.0,
            # variance component fraction (irreducible with just bias correction)
            noise_fraction=corrected_mae / raw_mae if raw_mae > 0 else 1.0,
        ))
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260506)

    # --- Load predictions for all available seeds ---
    all_preds = []
    for seed in SEEDS:
        df = load_predictions(seed)
        if df is not None:
            all_preds.append(df)
            print(f"  Loaded predictions for seed {seed}: {len(df)} rows")
        else:
            print(f"  No predictions found for seed {seed}")

    if not all_preds:
        print("ERROR: No prediction files found.")
        return

    # Add test-split filter
    test_ids = set(pd.read_csv(SPLITS_DIR / "p1_test_buildings.csv")["building_id"])
    all_preds_df = pd.concat(all_preds, ignore_index=True)
    all_preds_df = all_preds_df[all_preds_df["building_id"].isin(test_ids)]
    print(f"\n  Total test predictions: {len(all_preds_df)} rows "
          f"({all_preds_df['building_id'].nunique()} buildings, "
          f"{all_preds_df['seed'].nunique()} seeds)")

    # --- Analysis A: Oracle bias decomposition ---
    print("\n=== A. Oracle Bias Decomposition ===")
    bias_df = compute_oracle_bias(all_preds_df)
    bias_df.to_csv(TABLES_DIR / "bias_per_building.csv", index=False)

    # Aggregate over seeds
    agg = bias_df.groupby("building_id").agg(
        n_seeds=("seed", "count"),
        mean_raw_mae=("raw_mae", "mean"),
        mean_corrected_mae=("corrected_mae", "mean"),
        mean_bias_fraction=("bias_fraction", "mean"),
        mean_oracle_bias=("oracle_bias", "mean"),
        mean_oracle_bias_abs=("oracle_bias_abs", "mean"),
    ).reset_index()

    overall_bias_frac = agg["mean_bias_fraction"].mean()
    bias_frac_ci = bootstrap_ci(agg["mean_bias_fraction"].to_numpy(), rng)
    oracle_abs_ci = bootstrap_ci(agg["mean_oracle_bias_abs"].to_numpy(), rng)
    raw_mae_ci = bootstrap_ci(agg["mean_raw_mae"].to_numpy(), rng)
    corrected_mae_ci = bootstrap_ci(agg["mean_corrected_mae"].to_numpy(), rng)
    print(f"  Mean bias fraction (oracle): {overall_bias_frac:.3f} "
          f"(i.e., {overall_bias_frac*100:.1f}% of MAE is correctable by oracle bias)")
    print(f"  Bootstrap 95% CI bias fraction: [{bias_frac_ci[0]:.3f}, {bias_frac_ci[1]:.3f}]")
    print(f"  Mean |oracle_bias|: {agg['mean_oracle_bias_abs'].mean():.4f}")
    print(f"  Bootstrap 95% CI |oracle_bias|: [{oracle_abs_ci[0]:.4f}, {oracle_abs_ci[1]:.4f}]")
    print(f"  Fraction with |oracle_bias| > 0.005: "
          f"{(agg['mean_oracle_bias_abs'] > 0.005).mean():.2f}")

    summary_rows = [dict(
        analysis="oracle_bias_fraction",
        description="Fraction of MAE attributable to per-building offset",
        value=round(overall_bias_frac, 4),
        n_buildings=len(agg),
        ci_low=round(bias_frac_ci[0], 4),
        ci_high=round(bias_frac_ci[1], 4),
    )]
    summary_rows.extend(
        [
            dict(
                analysis="mean_oracle_bias_abs",
                description="Mean absolute per-building oracle offset",
                value=round(float(agg["mean_oracle_bias_abs"].mean()), 4),
                n_buildings=len(agg),
                ci_low=round(oracle_abs_ci[0], 4),
                ci_high=round(oracle_abs_ci[1], 4),
            ),
            dict(
                analysis="raw_macro_mae",
                description="Mean per-building cold-start MAE before oracle bias correction",
                value=round(float(agg["mean_raw_mae"].mean()), 4),
                n_buildings=len(agg),
                ci_low=round(raw_mae_ci[0], 4),
                ci_high=round(raw_mae_ci[1], 4),
            ),
            dict(
                analysis="oracle_corrected_macro_mae",
                description="Mean per-building MAE after oracle bias correction",
                value=round(float(agg["mean_corrected_mae"].mean()), 4),
                n_buildings=len(agg),
                ci_low=round(corrected_mae_ci[0], 4),
                ci_high=round(corrected_mae_ci[1], 4),
            ),
        ]
    )

    # --- Analysis B: Metadata predictability of oracle bias ---
    print("\n=== B. Metadata Predictability of Oracle Bias ===")
    meta = pd.read_csv(DATA_DIR / "graph_metadata_features.csv")
    merged = agg.merge(meta, on="building_id", how="inner")

    # Fill missing with median
    feats_available = [c for c in METADATA_NUMERIC if c in merged.columns]
    X = merged[feats_available].copy()
    for col in X.columns:
        X[col] = X[col].fillna(X[col].median())
    y = merged["mean_oracle_bias"].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    # Ridge regression (avoid overfit on small n)
    ridge = Ridge(alpha=1.0)
    r2_scores = cross_val_score(ridge, X_sc, y, cv=5, scoring="r2")
    r2_mean = float(r2_scores.mean())
    print(f"  Ridge R2 (5-fold CV, numeric metadata -> oracle_bias): {r2_mean:.4f}")
    print(f"  Features used: {feats_available}")

    # Spearman per feature
    print("  Spearman correlations (metadata feature vs oracle_bias):")
    for feat in feats_available:
        v = merged[feat].fillna(merged[feat].median()).values
        rho, p = stats.spearmanr(v, y)
        sig = "*" if p < 0.05 else ""
        print(f"    {feat:45s}: rho={rho:+.3f}  p={p:.3f} {sig}")

    summary_rows.append(dict(
        analysis="metadata_regression_r2",
        description="CV Ridge R2 predicting oracle bias from metadata",
        value=round(r2_mean, 4),
        n_buildings=len(merged),
        ci_low=round(float(r2_scores.min()), 4),
        ci_high=round(float(r2_scores.max()), 4),
    ))

    # Nonlinear metadata predictability check with numeric + categorical metadata.
    print("\n=== B2. Nonlinear Metadata Predictability ===")
    nonlinear_cols = [c for c in METADATA_NUMERIC + METADATA_CATEGORICAL if c in merged.columns]
    X_nl = merged[nonlinear_cols].copy()
    for col in X_nl.columns:
        if col in METADATA_NUMERIC:
            X_nl[col] = pd.to_numeric(X_nl[col], errors="coerce").fillna(pd.to_numeric(X_nl[col], errors="coerce").median())
        else:
            X_nl[col] = X_nl[col].fillna("missing").astype(str)
    X_nl = pd.get_dummies(X_nl, columns=[c for c in METADATA_CATEGORICAL if c in X_nl.columns], dummy_na=False)
    cv = KFold(n_splits=5, shuffle=True, random_state=20260506)
    nonlinear_models = {
        "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=8, random_state=20260506, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=8, random_state=20260506, n_jobs=-1),
    }
    nonlinear_rows = []
    for name, model in nonlinear_models.items():
        scores = cross_val_score(model, X_nl, y, cv=cv, scoring="r2")
        row = {
            "model": name,
            "r2_mean": float(scores.mean()),
            "r2_std": float(scores.std()),
            "r2_min": float(scores.min()),
            "r2_max": float(scores.max()),
            "n_features": int(X_nl.shape[1]),
        }
        nonlinear_rows.append(row)
        print(f"  {name}: R2={row['r2_mean']:.4f} ± {row['r2_std']:.4f} "
              f"(fold range [{row['r2_min']:.4f}, {row['r2_max']:.4f}], features={row['n_features']})")
    nonlinear_df = pd.DataFrame(nonlinear_rows)
    nonlinear_df.to_csv(TABLES_DIR / "bias_metadata_nonlinear_regression.csv", index=False)
    best_nl = nonlinear_df.sort_values("r2_mean", ascending=False).iloc[0]
    summary_rows.append(dict(
        analysis="metadata_nonlinear_best_r2",
        description=f"Best CV R2 predicting oracle bias from nonlinear metadata model ({best_nl['model']})",
        value=round(float(best_nl["r2_mean"]), 4),
        n_buildings=len(merged),
        ci_low=round(float(best_nl["r2_min"]), 4),
        ci_high=round(float(best_nl["r2_max"]), 4),
    ))

    # --- Analysis C: Within-site vs between-site variance ---
    print("\n=== C. Within-Site vs Between-Site Variance ===")
    merged2 = agg.merge(meta[["building_id", "site_id", "primaryspaceusage"]], on="building_id", how="inner")
    total_var = merged2["mean_oracle_bias"].var()

    site_means = merged2.groupby("site_id")["mean_oracle_bias"].mean()
    grand_mean = merged2["mean_oracle_bias"].mean()
    between_var = ((site_means - grand_mean) ** 2).mean()
    within_var = total_var - between_var

    pct_between = between_var / total_var * 100 if total_var > 0 else 0
    pct_within = within_var / total_var * 100 if total_var > 0 else 100

    print(f"  Total variance: {total_var:.6f}")
    print(f"  Between-site variance: {between_var:.6f}  ({pct_between:.1f}%)")
    print(f"  Within-site variance:  {within_var:.6f}  ({pct_within:.1f}%)")

    # Bootstrap sites by building to quantify uncertainty in the variance split.
    within_boot = []
    building_rows = merged2.reset_index(drop=True)
    for _ in range(5000):
        sample_idx = rng.choice(len(building_rows), size=len(building_rows), replace=True)
        sample = building_rows.iloc[sample_idx]
        total_var_b = sample["mean_oracle_bias"].var()
        if not np.isfinite(total_var_b) or total_var_b <= 0:
            continue
        site_means_b = sample.groupby("site_id")["mean_oracle_bias"].mean()
        grand_mean_b = sample["mean_oracle_bias"].mean()
        between_var_b = ((site_means_b - grand_mean_b) ** 2).mean()
        within_boot.append((total_var_b - between_var_b) / total_var_b * 100)
    within_ci = tuple(np.nanpercentile(within_boot, [2.5, 97.5]))
    print(f"  Bootstrap 95% CI within-site variance pct: [{within_ci[0]:.1f}%, {within_ci[1]:.1f}%]")

    # One-way ANOVA site effect
    groups = [grp["mean_oracle_bias"].values for _, grp in merged2.groupby("site_id") if len(grp) >= 3]
    if groups:
        f_stat, p_anova = stats.f_oneway(*groups)
        print(f"  ANOVA site effect: F={f_stat:.2f}, p={p_anova:.4f}")

    summary_rows.append(dict(
        analysis="within_site_variance_pct",
        description="% of oracle bias variance within (not between) sites",
        value=round(pct_within, 1),
        n_buildings=len(merged2),
        ci_low=round(float(within_ci[0]), 1),
        ci_high=round(float(within_ci[1]), 1),
    ))

    # --- Fisher combined p for GNN vs MLP (corrects the stats table) ---
    print("\n=== D. Fisher Combined p (GNN vs MLP, 5 seeds) ===")
    diag = pd.read_csv(TABLES_DIR / "diagnostic_transfer_stats.csv")
    ps = diag["wilcoxon_pvalue"].values
    chi2 = -2 * np.sum(np.log(ps))
    df_fisher = 2 * len(ps)
    p_fisher = 1 - stats.chi2.cdf(chi2, df_fisher)
    z_combined = sum(stats.norm.ppf(1 - p) for p in ps) / np.sqrt(len(ps))
    p_stouffer = float(1 - stats.norm.cdf(z_combined))
    print(f"  Fisher method: chi2={chi2:.3f}, df={df_fisher}, p={p_fisher:.4f}")
    print(f"  Stouffer method: Z={z_combined:.3f}, p={p_stouffer:.4f}")
    print(f"  Median RI across seeds: {diag['median_relative_improvement'].values}")

    summary_rows.append(dict(
        analysis="fisher_combined_p",
        description="Fisher combined p-value across 5 seeds (GNN vs MLP Wilcoxon)",
        value=round(p_fisher, 4),
        n_buildings=int(diag["n_buildings"].mean()),
        ci_low=np.nan,
        ci_high=np.nan,
    ))

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "bias_decomposition_summary.csv", index=False)

    print(f"\n=== KEY NUMBERS FOR PAPER ===")
    print(f"  Oracle bias fraction: {overall_bias_frac*100:.1f}% of cold-start MAE is pure offset")
    print(f"  Metadata R2 for bias: {r2_mean:.3f} (low = bias not predictable from metadata)")
    print(f"  Within-site variance: {pct_within:.1f}% (high = bias is building-specific, not site-specific)")
    print(f"  Fisher combined p (GNN vs MLP): {p_fisher:.4f} (not significant)")
    print(f"  -> Use Median RI in Table 1, not Mean RI")
    print(f"  Median RI per seed: {dict(zip(diag['seed'].values, diag['median_relative_improvement'].values))}")
    print(f"\nWrote to {TABLES_DIR}")


if __name__ == "__main__":
    main()
