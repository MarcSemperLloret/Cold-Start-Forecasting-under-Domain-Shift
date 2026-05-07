from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["timestamp"].dt.hour
    out["dayofweek"] = out["timestamp"].dt.dayofweek
    out["month"] = out["timestamp"].dt.month
    out["is_weekend"] = out["dayofweek"].isin([5, 6]).astype("int8")
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


def add_weather_features(df: pd.DataFrame, weather_path: Path) -> pd.DataFrame:
    weather = pd.read_csv(weather_path, parse_dates=["timestamp"])
    return df.merge(weather, on=["timestamp", "site_id"], how="left")


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_sqm"] = np.log1p(out["sqm"])
    return out


def add_lag_features(
    df: pd.DataFrame,
    lags: tuple[int, ...] = (1, 24, 168),
    rolling_windows: tuple[int, ...] = (24, 168),
) -> pd.DataFrame:
    out = df.sort_values(["building_id", "timestamp"]).copy()
    grouped = out.groupby("building_id", sort=False)["target"]
    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)
    shifted = grouped.shift(1)
    for window in rolling_windows:
        out[f"rolling_mean_{window}"] = shifted.groupby(out["building_id"], sort=False).rolling(window, min_periods=max(2, window // 4)).mean().reset_index(level=0, drop=True)
    return out


def base_feature_columns() -> list[str]:
    return [
        "site_id",
        "primaryspaceusage",
        "sub_primaryspaceusage",
        "log_sqm",
        "lat",
        "lng",
        "airTemperature",
        "cloudCoverage",
        "dewTemperature",
        "precipDepth1HR",
        "precipDepth6HR",
        "seaLvlPressure",
        "windDirection",
        "windSpeed",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]


def context_feature_columns() -> list[str]:
    return base_feature_columns() + [
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
        "rolling_mean_168",
    ]


def categorical_columns() -> list[str]:
    return ["site_id", "primaryspaceusage", "sub_primaryspaceusage"]
