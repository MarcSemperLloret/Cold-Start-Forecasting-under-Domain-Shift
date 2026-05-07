from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_DIR / "results" / "tables"

SEEDS = [0, 7, 42, 99, 123]
PROTOCOLS = ["p1", "p2"]
MODELS = ["mlp", "gnn"]
WINDOWS = [0, 1, 7, 30]


def macro_metrics(frame: pd.DataFrame) -> dict[str, float]:
    rows = []
    for building_id, group in frame.groupby("building_id", sort=False):
        y = np.expm1(group["target"].to_numpy(dtype=float))
        yhat = np.expm1(group["prediction_cal"].to_numpy(dtype=float))
        scale = np.mean(np.abs(y))
        rows.append(
            {
                "building_id": building_id,
                "mae_log": np.mean(np.abs(group["target"] - group["prediction_cal"])),
                "mae_intensity": np.mean(np.abs(y - yhat)),
                "nmae_intensity": np.mean(np.abs(y - yhat)) / scale if scale > 0 else np.nan,
            }
        )
    metrics = pd.DataFrame(rows)
    return {
        "n_buildings": int(metrics["building_id"].nunique()),
        "macro_mae_log": float(metrics["mae_log"].mean()),
        "macro_mae_intensity": float(metrics["mae_intensity"].mean()),
        "macro_nmae_intensity": float(metrics["nmae_intensity"].mean()),
    }


def apply_bias_calibration(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["prediction_cal"] = df["prediction"]
    if days == 0:
        return df

    calibrated = []
    for _, group in df.groupby("building_id", sort=False):
        group = group.sort_values("timestamp").copy()
        start = group["timestamp"].min()
        cutoff = start + pd.Timedelta(days=days)
        cal = group[group["timestamp"] < cutoff]
        eval_group = group[group["timestamp"] >= cutoff].copy()
        bias = float((cal["target"] - cal["prediction"]).mean()) if len(cal) else 0.0
        eval_group["prediction_cal"] = eval_group["prediction"] + bias
        calibrated.append(eval_group)
    return pd.concat(calibrated, ignore_index=True)


def summarize() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for protocol in PROTOCOLS:
        for model in MODELS:
            for seed in SEEDS:
                path = TABLES_DIR / f"fewshot_preds_cache_{model}_seed{seed}_{protocol}.csv"
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                for days in WINDOWS:
                    metrics = macro_metrics(apply_bias_calibration(frame, days))
                    rows.append(
                        {
                            "protocol": protocol.upper(),
                            "model": model.upper(),
                            "seed": seed,
                            "days": days,
                            **metrics,
                        }
                    )

    by_seed = pd.DataFrame(rows)
    aggregate = (
        by_seed.groupby(["protocol", "model", "days"], as_index=False)
        .agg(
            n_buildings=("n_buildings", "first"),
            macro_mae_log_mean=("macro_mae_log", "mean"),
            macro_mae_log_std=("macro_mae_log", "std"),
            macro_mae_intensity_mean=("macro_mae_intensity", "mean"),
            macro_mae_intensity_std=("macro_mae_intensity", "std"),
            macro_nmae_intensity_mean=("macro_nmae_intensity", "mean"),
            macro_nmae_intensity_std=("macro_nmae_intensity", "std"),
        )
        .sort_values(["protocol", "model", "days"])
    )
    return by_seed, aggregate


def main() -> None:
    by_seed, aggregate = summarize()
    by_seed.to_csv(TABLES_DIR / "original_scale_metrics_by_seed.csv", index=False)
    aggregate.to_csv(TABLES_DIR / "original_scale_metrics_summary.csv", index=False)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
