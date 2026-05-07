from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGS_DIR = PROJECT_DIR / "results" / "figures"
IDEAL_PROCESSED = PROJECT_DIR / "data" / "processed_ideal"


DATASETS = {
    "BDG2-P1": {
        "pattern": "fewshot_preds_cache_{variant}_seed{seed}_p1.csv",
        "variants": ["mlp", "gnn"],
        "seeds": [0, 7, 42, 99, 123],
    },
    "BDG2-P2": {
        "pattern": "fewshot_preds_cache_{variant}_seed{seed}_p2.csv",
        "variants": ["mlp", "gnn"],
        "seeds": [0, 7, 42, 99, 123],
    },
    "IDEAL": {
        "pattern": "ideal_preds_cache_mlp_seed{seed}.csv",
        "variants": ["mlp"],
        "seeds": [0, 7, 42, 99, 123],
    },
}


def _cache_path(dataset: str, variant: str, seed: int) -> Path:
    cfg = DATASETS[dataset]
    if dataset == "IDEAL":
        return TABLES_DIR / cfg["pattern"].format(seed=seed, variant=variant)
    return TABLES_DIR / cfg["pattern"].format(seed=seed, variant=variant)


def calibrate_group(grp: pd.DataFrame, n_days: int, method: str) -> pd.DataFrame | None:
    grp = grp.sort_values("timestamp").copy()
    if n_days == 0:
        if method.startswith("local_"):
            return None
        out = grp.copy()
        out["calibrated_prediction"] = out["prediction"]
        return out

    start = grp["timestamp"].min()
    calib_end = start + pd.Timedelta(days=n_days)
    calib = grp[grp["timestamp"] < calib_end].copy()
    eval_part = grp[grp["timestamp"] >= calib_end].copy()
    if len(calib) < 2 or len(eval_part) < 5:
        return None

    if method == "bias":
        bias = float((calib["target"] - calib["prediction"]).mean())
        eval_part["calibrated_prediction"] = eval_part["prediction"] + bias
    elif method == "affine":
        if len(calib) < 4 or calib["prediction"].std() < 1e-8:
            bias = float((calib["target"] - calib["prediction"]).mean())
            eval_part["calibrated_prediction"] = eval_part["prediction"] + bias
        else:
            a, b = np.polyfit(calib["prediction"].to_numpy(), calib["target"].to_numpy(), deg=1)
            a = float(np.clip(a, 0.25, 2.5))
            b = float(np.clip(b, -5.0, 5.0))
            eval_part["calibrated_prediction"] = a * eval_part["prediction"] + b
    elif method == "hour_bias":
        global_bias = float((calib["target"] - calib["prediction"]).mean())
        calib["hour"] = calib["timestamp"].dt.hour
        hour_bias = (calib["target"] - calib["prediction"]).groupby(calib["hour"]).mean().to_dict()
        eval_part["hour"] = eval_part["timestamp"].dt.hour
        eval_part["calibrated_prediction"] = eval_part["prediction"] + eval_part["hour"].map(hour_bias).fillna(global_bias)
        eval_part = eval_part.drop(columns=["hour"])
    elif method == "local_mean":
        eval_part["calibrated_prediction"] = float(calib["target"].mean())
    elif method == "local_hour_profile":
        global_mean = float(calib["target"].mean())
        calib["hour"] = calib["timestamp"].dt.hour
        hour_mean = calib["target"].groupby(calib["hour"]).mean().to_dict()
        eval_part["hour"] = eval_part["timestamp"].dt.hour
        eval_part["calibrated_prediction"] = eval_part["hour"].map(hour_mean).fillna(global_mean)
        eval_part = eval_part.drop(columns=["hour"])
    else:
        raise ValueError(method)
    return eval_part


def per_building_metrics(df: pd.DataFrame, dataset: str, variant: str, seed: int, n_days: int, method: str) -> pd.DataFrame:
    rows = []
    for bid, grp in df.groupby("building_id", sort=False):
        if len(grp) < 5:
            continue
        rows.append(
            {
                "dataset": dataset,
                "variant": variant,
                "seed": seed,
                "method": method,
                "n_days": n_days,
                "building_id": bid,
                "n": len(grp),
                "mae": mean_absolute_error(grp["target"], grp["calibrated_prediction"]),
            }
        )
    return pd.DataFrame(rows)


def compute_extended_calibration(days: list[int], methods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_building = []
    curves = []
    for dataset, cfg in DATASETS.items():
        for variant in cfg["variants"]:
            for seed in cfg["seeds"]:
                active_methods = []
                for method in methods:
                    if method.startswith("local_") and variant != cfg["variants"][0]:
                        continue
                    active_methods.append(method)
                path = _cache_path(dataset, variant, seed)
                if not path.exists():
                    print(f"missing cache: {path.name}")
                    continue
                preds = pd.read_csv(path, parse_dates=["timestamp"])
                for method in active_methods:
                    out_variant = "local" if method.startswith("local_") else variant
                    for n_days in days:
                        parts = []
                        for _, grp in preds.groupby("building_id", sort=False):
                            cal = calibrate_group(grp, n_days, method)
                            if cal is not None:
                                parts.append(cal)
                        if not parts:
                            continue
                        cal_df = pd.concat(parts, ignore_index=True)
                        pb = per_building_metrics(cal_df, dataset, out_variant, seed, n_days, method)
                        if pb.empty:
                            continue
                        per_building.append(pb)
                        curves.append(
                            {
                                "dataset": dataset,
                                "variant": out_variant,
                                "seed": seed,
                                "method": method,
                                "n_days": n_days,
                                "n_buildings": int(pb["building_id"].nunique()),
                                "macro_mae": float(pb["mae"].mean()),
                                "median_mae": float(pb["mae"].median()),
                                "p90_mae": float(pb["mae"].quantile(0.90)),
                            }
                        )
    curve_df = pd.DataFrame(curves)
    pb_df = pd.concat(per_building, ignore_index=True) if per_building else pd.DataFrame()
    return curve_df, pb_df


def bootstrap_reductions(pb: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    keys = ["dataset", "variant", "method", "seed"]
    for key, grp in pb.groupby(keys, sort=False):
        wide = grp.pivot_table(index="building_id", columns="n_days", values="mae", aggfunc="mean")
        if 0 not in wide.columns:
            continue
        for day in [1, 7, 30]:
            if day not in wide.columns:
                continue
            sub = wide[[0, day]].dropna()
            if len(sub) < 10:
                continue
            reductions = []
            vals = sub.to_numpy()
            n = len(vals)
            for _ in range(n_boot):
                idx = rng.integers(0, n, size=n)
                base = vals[idx, 0].mean()
                cal = vals[idx, 1].mean()
                reductions.append(1.0 - cal / base)
            lo, hi = np.quantile(reductions, [0.025, 0.975])
            rows.append(
                {
                    "dataset": key[0],
                    "variant": key[1],
                    "method": key[2],
                    "seed": key[3],
                    "n_days": day,
                    "n_buildings": n,
                    "reduction_mean": float(np.mean(reductions)),
                    "reduction_ci_low": float(lo),
                    "reduction_ci_high": float(hi),
                }
            )
    return pd.DataFrame(rows)


def aggregate_curve(curve: pd.DataFrame) -> pd.DataFrame:
    return (
        curve.groupby(["dataset", "variant", "method", "n_days"], as_index=False)
        .agg(
            macro_mae_mean=("macro_mae", "mean"),
            macro_mae_std=("macro_mae", "std"),
            n_seeds=("seed", "nunique"),
            n_buildings=("n_buildings", "mean"),
        )
    )


def ideal_bias_predictability() -> pd.DataFrame:
    rows = []
    metadata = pd.read_csv(IDEAL_PROCESSED / "metadata.csv")
    numeric = [
        "residents",
        "urban_rural_class",
        "yearbuilt",
        "new_build_year",
        "occupied_days",
        "occupied_nights",
        "numberoffloors",
        "missing_ratio",
    ]
    categorical = [
        "site_id",
        "install_type",
        "study_class",
        "hometype",
        "income_band",
        "equivalised_income",
        "occupancy",
        "urban_rural_name",
        "build_era",
        "smart_monitors",
        "smart_automation",
        "entry_floor",
        "outdoor_space",
        "outdoor_drying",
    ]
    for col in numeric:
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")

    for path in sorted(TABLES_DIR.glob("ideal_preds_cache_mlp_seed*.csv")):
        seed = int(path.stem.split("seed")[-1])
        preds = pd.read_csv(path)
        bias = (
            preds.assign(residual=preds["target"] - preds["prediction"])
            .groupby("building_id", as_index=False)["residual"]
            .mean()
            .rename(columns={"residual": "oracle_bias"})
        )
        df = metadata.merge(bias, on="building_id", how="inner")
        X = df[numeric + categorical]
        y = df["oracle_bias"].to_numpy()
        pre = ColumnTransformer(
            [
                ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
                        ]
                    ),
                    categorical,
                ),
            ]
        )
        model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=10.0))])
        cv = min(5, len(df))
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
        rows.append(
            {
                "dataset": "IDEAL",
                "seed": seed,
                "n_buildings": len(df),
                "ridge_cv_r2_mean": float(scores.mean()),
                "ridge_cv_r2_std": float(scores.std()),
                "mean_abs_bias": float(np.abs(y).mean()),
            }
        )
    return pd.DataFrame(rows)


def make_external_validation_figure(agg: pd.DataFrame, fmt: str, dpi: int) -> None:
    import matplotlib.pyplot as plt

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plot = agg[(agg["method"] == "bias") & (agg["variant"].isin(["mlp", "local"]))].copy()
    plot = plot[plot["variant"] == "mlp"].copy()
    order = ["BDG2-P1", "BDG2-P2", "IDEAL"]
    colors = {"BDG2-P1": "#2166ac", "BDG2-P2": "#d6604d", "IDEAL": "#1b9e77"}
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for dataset in order:
        sub = plot[plot["dataset"] == dataset].sort_values("n_days")
        if sub.empty:
            continue
        ax.errorbar(
            sub["n_days"],
            sub["macro_mae_mean"],
            yerr=sub["macro_mae_std"].fillna(0),
            marker="o",
            lw=1.8,
            capsize=3,
            color=colors[dataset],
            label=dataset,
        )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 7, 30])
    ax.set_xticklabels(["0", "1", "7", "30"])
    ax.set_xlabel("Days of local calibration")
    ax.set_ylabel("Macro-MAE")
    ax.set_title("External validation of rapid local calibration")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = FIGS_DIR / f"fig_external_validation.{fmt}"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="+", type=int, default=[0, 1, 7, 30])
    parser.add_argument("--methods", nargs="+", default=["bias", "affine", "hour_bias", "local_mean", "local_hour_profile"])
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    curve, pb = compute_extended_calibration(args.days, args.methods)
    curve.to_csv(TABLES_DIR / "calibration_extended_curve.csv", index=False)
    pb.to_csv(TABLES_DIR / "calibration_extended_by_building.csv", index=False)

    agg = aggregate_curve(curve)
    agg.to_csv(TABLES_DIR / "calibration_extended_summary.csv", index=False)

    boot = bootstrap_reductions(pb, args.n_boot, args.seed)
    boot.to_csv(TABLES_DIR / "calibration_bootstrap_reductions.csv", index=False)

    ideal_pred = ideal_bias_predictability()
    ideal_pred.to_csv(TABLES_DIR / "ideal_bias_predictability.csv", index=False)

    make_external_validation_figure(agg, args.fmt, args.dpi)

    print("\n=== Extended calibration summary ===")
    print(agg.to_string(index=False))
    print("\n=== Bootstrap reductions, averaged across seeds ===")
    if not boot.empty:
        print(
            boot.groupby(["dataset", "variant", "method", "n_days"], as_index=False)
            .agg(
                reduction_mean=("reduction_mean", "mean"),
                ci_low=("reduction_ci_low", "mean"),
                ci_high=("reduction_ci_high", "mean"),
                n_seeds=("seed", "nunique"),
            )
            .to_string(index=False)
        )
    print("\n=== IDEAL bias predictability ===")
    print(ideal_pred.to_string(index=False))


if __name__ == "__main__":
    main()
