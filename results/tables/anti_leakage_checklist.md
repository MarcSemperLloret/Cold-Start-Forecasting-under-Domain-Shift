# Anti-Leakage Checklist

- Dataset version: `D-clean` uses electricity buildings with missingness <= 15% and valid `sqm`.
- Split protocol: P1 leave-building-out, with disjoint train/valid/test building IDs.
- Target: `log(1 + kWh / sqm)`.
- LightGBM initial baseline uses metadata, calendar and weather only; it does not use target lags or test-building consumption.
- Model training period for initial baseline: timestamps before `2016-11-01`.
- Test period: timestamps from `2017-01-01` onward.
- Scaling/encoding in future neural models must be fit on train buildings only.
- Graph construction in future stages must use metadata/weather only, never consumption-derived similarities for test buildings.
