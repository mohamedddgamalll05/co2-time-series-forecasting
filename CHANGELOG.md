# Changelog

## 2026-12 — Portfolio release: re-evaluation (AI-assisted)
Made with AI assistance (Claude) and checked against the original notebook's outputs.
- **Fixed an unfair comparison:** ARIMA had been scored multi-step and the LSTM one-step-ahead, on different windows. All models are now scored on the same 106 test months under both protocols.
- **Fixed scaler leakage:** the LSTM's MinMaxScaler had been fitted on the full series, test data included. It is now fitted on training data only.
- **Fixed the residual check:** Ljung-Box had included the model's start-up residuals, giving p = 1.0. They are now excluded (25 months).
- Added naive, seasonal naive and seasonal naive + drift baselines, a SARIMA order search on training data only, and an LSTM on monthly differences.
- Added `src/co2forecast/core.py` with 10 unit tests, and CI.

## 2025 — Original course project (own work)
- `notebooks/Time_Series_CO2_Project.ipynb`: monthly resampling, interpolation, ADF tests, log-differencing, ACF/PACF, AIC grid search, ARIMA(2,1,1), residual diagnostics, TensorFlow LSTM, 24-month future forecast. Figures in `docs/figures/original/`.
