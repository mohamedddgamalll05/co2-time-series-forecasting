# CO₂ Time-Series Forecasting: ARIMA, SARIMA, LSTM and Honest Baselines

Forecasting monthly atmospheric CO₂ at Mauna Loa (1958–2001). The original course project compared ARIMA with an LSTM. This version re-evaluates every model, plus naive baselines, **under one chronological protocol**. That fixed an unfair comparison and reversed several conclusions.

![Multi-step forecasts vs actual](docs/figures/multistep_forecast_comparison.png)

## Data
- `statsmodels.datasets.co2`: weekly Mauna Loa readings bundled with statsmodels (no download needed), averaged to **526 monthly values** (Mar 1958 – Dec 2001).
- 5 months with no weekly reading are filled by time interpolation.
- **Split:** first 80% for training (420 months, to Feb 1993), last 106 months for testing (Mar 1993 – Dec 2001). No shuffling.

## Evaluation protocols

| Protocol | Question it answers | Uses test data? |
|---|---|---|
| **A. Multi-step** | Standing at Feb 1993, how well can we forecast the next 106 months? | No |
| **B. One-step-ahead** | Forecast month *t* given the true values up to *t−1* (model parameters fixed on training) | Past values only |

The original notebook scored ARIMA under protocol A but the LSTM under protocol B, so its conclusion "ARIMA beats LSTM" compared two different tasks.

## Results (`results/metrics.json`, RMSE and MAE in ppm, lower is better)

**A. Multi-step (106 months)**

| Model | RMSE | MAE |
|---|---|---|
| LSTM on monthly differences (recursive) | **2.31** | 1.93 |
| Seasonal naive + drift (baseline) | 2.53 | 2.12 |
| SARIMA(2,1,0)(0,1,1)₁₂ | 3.27 | 2.80 |
| LSTM on levels (recursive) | 5.74 | 4.92 |
| Naive (last value) | 8.69 | 7.43 |
| Seasonal naive | 9.13 | 7.93 |
| ARIMA(2,1,1): the original model | 9.84 | 8.60 |

**B. One-step-ahead**

| Model | RMSE | MAE |
|---|---|---|
| SARIMA(2,1,0)(0,1,1)₁₂ | **0.29** | 0.24 |
| LSTM on monthly differences | 0.32 | 0.25 |
| ARIMA(2,1,1): the original model | 0.69 | 0.55 |
| Naive | 1.27 | 1.13 |
| Seasonal naive | 1.79 | 1.63 |
| LSTM on levels | 2.56 | 2.26 |

**What this shows**
- **Seasonality matters most.** The original ARIMA has no seasonal term, so its long-range forecast flattens out (orange line) and is worse than a naive forecast. SARIMA's seasonal moving-average term halves one-step error.
- **A simple seasonal-plus-drift baseline is hard to beat.** Only one model beat it over the long horizon, and only by about 0.2 ppm.
- **Why the original LSTM failed:** 79% of test months are above the training maximum. A min-max-scaled LSTM cannot output values outside the range it saw in training. Modelling month-to-month **changes** fixes that.
- **Every long-range forecast runs low** in the late 1990s: CO₂ growth accelerated beyond the 1958–1993 trend.

**Residual check:** Ljung-Box on SARIMA residuals gives p = 0.076 (lag 12) and p = 0.10 (lag 24), so there is no significant leftover autocorrelation at the 5% level. The first 25 residuals are start-up values of the differenced state-space model and are excluded. Including them produced the notebook's misleading p = 1.0.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_evaluation.py   # ~10–20 min on a laptop CPU (SARIMA grid + two LSTMs)
pytest -q                          # 10 tests: split, baselines, metrics, windows, dataset
```

`notebooks/Time_Series_CO2_Project.ipynb` is the original exploratory notebook: ADF tests, decomposition, ACF/PACF, AIC grid, residual plots. Its figures are in `docs/figures/original/`.

## Structure

```
src/co2forecast/core.py      data loading, chronological split, baselines, metrics, windowing (unit-tested)
scripts/run_evaluation.py    SARIMA order selection on training data only (AIC), ARIMA, LSTMs, both protocols, figures
results/                     metrics.json and protocol tables (CSV)
```

## Limitations
- **The LSTM results come from one seed.** The 0.2 ppm long-horizon margin over the baseline is within what a different seed could change.
- One train/test split. Rolling-origin cross-validation would give a variance estimate.
- The data ends in 2001 (the statsmodels copy). Current NOAA data would extend the test period.
- SARIMA orders were searched on a small grid (p, q ≤ 2; P, Q ≤ 1).

## Credits and licensing
- **Code:** MIT. The Mauna Loa data was collected by Scripps/NOAA and is distributed with statsmodels.
- The re-evaluation code and this README were written with AI assistance (Claude). See `CHANGELOG.md`.
