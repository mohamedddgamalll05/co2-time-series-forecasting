"""Evaluate baselines, ARIMA, SARIMA and an LSTM on the same chronological split.

Two protocols, reported separately because they answer different questions:
  A. multi-step: forecast all test months from the end of training (no test data used).
  B. one-step-ahead: forecast month t using the true values up to t-1 (model parameters fixed on training).

Usage: python scripts/run_evaluation.py  (writes results/ and docs/figures/)
"""
import itertools
import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from co2forecast import core  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
FIG = "docs/figures"
os.makedirs(FIG, exist_ok=True)
os.makedirs("results", exist_ok=True)


def fit_sarimax(y_log, order, seasonal_order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX(y_log, order=order, seasonal_order=seasonal_order,
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def select_sarima(train_log):
    """AIC grid on the TRAINING data only."""
    rows = []
    for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2)):
        try:
            r = fit_sarimax(train_log, (p, 1, q), (P, 1, Q, core.SEASON))
            rows.append({"order": (p, 1, q), "seasonal": (P, 1, Q, 12), "aic": r.aic})
        except Exception:
            continue
    rows.sort(key=lambda d: d["aic"])
    return rows


def lstm_diff_forecasts(train, test, lookback=12, max_epochs=200):
    """LSTM on first differences: predicts the month-to-month change, so it never has to
    output a level outside the training range (79% of test months exceed the training max)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks

    tf.keras.utils.set_random_seed(SEED)
    dtr = np.diff(train.values)
    mu, sd = dtr.mean(), dtr.std()  # standardised with TRAINING statistics only
    z = (dtr - mu) / sd
    X, y = core.make_windows(z, lookback)
    n_val = int(len(X) * 0.2)
    model = models.Sequential([layers.Input((lookback, 1)), layers.LSTM(32), layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit(X[:-n_val, :, None], y[:-n_val], validation_data=(X[-n_val:, :, None], y[-n_val:]),
                     epochs=max_epochs, batch_size=32, shuffle=False, verbose=0, callbacks=[es])
    full = np.concatenate([train.values, test.values])
    zfull = (np.diff(full) - mu) / sd
    n_tr = len(train)
    # B: one-step -- change for month t from true changes up to t-1, added to the true level at t-1
    Xt = np.stack([zfull[t - 1 - lookback:t - 1] for t in range(n_tr, len(full))])
    one_step = full[n_tr - 1:-1] + model.predict(Xt[:, :, None], verbose=0).ravel() * sd + mu
    # A: recursive multi-step
    window, level, multi = list(zfull[n_tr - 1 - lookback:n_tr - 1]), full[n_tr - 1], []
    for _ in range(len(test)):
        dz = float(model.predict(np.array(window[-lookback:])[None, :, None], verbose=0)[0, 0])
        level = level + dz * sd + mu
        multi.append(level)
        window.append(dz)
    return np.array(multi), one_step, len(hist.history["loss"])


def lstm_forecasts(train, test, lookback=12, max_epochs=200):
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks

    tf.keras.utils.set_random_seed(SEED)
    lo, hi = train.min(), train.max()  # scaler fitted on training data only
    scale = lambda v: (np.asarray(v, float) - lo) / (hi - lo)  # noqa: E731
    unscale = lambda v: np.asarray(v, float) * (hi - lo) + lo  # noqa: E731

    X, y = core.make_windows(scale(train.values), lookback)
    n_val = int(len(X) * 0.2)  # last 20% of training windows, chronological
    model = models.Sequential([layers.Input((lookback, 1)), layers.LSTM(32), layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit(X[:-n_val, :, None], y[:-n_val], validation_data=(X[-n_val:, :, None], y[-n_val:]),
                     epochs=max_epochs, batch_size=32, shuffle=False, verbose=0, callbacks=[es])

    full = scale(pd.concat([train, test]).values)
    n_tr = len(train)
    # B: one-step, true history
    Xt = np.stack([full[t - lookback:t] for t in range(n_tr, len(full))])
    one_step = unscale(model.predict(Xt[:, :, None], verbose=0).ravel())
    # A: recursive multi-step, feeding its own predictions
    window = list(full[n_tr - lookback:n_tr])
    multi = []
    for _ in range(len(test)):
        nxt = float(model.predict(np.array(window[-lookback:])[None, :, None], verbose=0)[0, 0])
        multi.append(nxt)
        window.append(nxt)
    return unscale(multi), one_step, len(hist.history["loss"])


def main():
    t0 = time.time()
    s = core.load_monthly()
    train, test = core.chronological_split(s, 0.8)
    h = len(test)
    tr_log, full_log = np.log(train), np.log(s)
    preds_a, preds_b = {}, {}

    preds_a["Naive"] = core.naive(train, h)
    preds_a["Seasonal naive"] = core.seasonal_naive(train, h)
    preds_a["Seasonal naive + drift"] = core.seasonal_naive_drift(train, h)
    preds_b["Naive"] = core.one_step_naive(s, test.index)
    preds_b["Seasonal naive"] = core.one_step_seasonal_naive(s, test.index)

    # Original notebook model: ARIMA(2,1,1) on log CO2, no seasonal term
    arima = fit_sarimax(tr_log, (2, 1, 1), (0, 0, 0, 0))
    preds_a["ARIMA(2,1,1) (original)"] = np.exp(arima.forecast(h).values)
    arima_ext = arima.append(np.log(test), refit=False)
    preds_b["ARIMA(2,1,1) (original)"] = np.exp(arima_ext.predict(start=len(train), end=len(s) - 1).values)

    grid = select_sarima(tr_log)
    best = grid[0]
    sar = fit_sarimax(tr_log, best["order"], best["seasonal"])
    name = f"SARIMA{best['order']}x{best['seasonal']}"
    preds_a[name] = np.exp(sar.forecast(h).values)
    sar_ext = sar.append(np.log(test), refit=False)
    preds_b[name] = np.exp(sar_ext.predict(start=len(train), end=len(s) - 1).values)

    from statsmodels.stats.diagnostic import acorr_ljungbox

    # d=1 and D=1 with a seasonal MA term: the state-space start-up residuals stay
    # large for about 2 seasons (checked: |resid| at t=12,13 is 3.8 and 0.73 on the log scale).
    burn = 2 * core.SEASON + 1
    lb = acorr_ljungbox(sar.resid[burn:], lags=[12, 24], return_df=True)

    lstm_multi, lstm_one, epochs = lstm_forecasts(train, test)
    preds_a["LSTM (recursive)"] = lstm_multi
    preds_b["LSTM"] = lstm_one
    dmulti, done, epochs_d = lstm_diff_forecasts(train, test)
    preds_a["LSTM on differences (recursive)"] = dmulti
    preds_b["LSTM on differences"] = done

    def table(preds):
        return sorted(({"model": k, "MAE_ppm": round(core.mae(test.values, v), 3),
                        "RMSE_ppm": round(core.rmse(test.values, v), 3)} for k, v in preds.items()),
                      key=lambda r: r["RMSE_ppm"])

    res = {
        "data": {"source": "statsmodels.datasets.co2 (Mauna Loa weekly, averaged to monthly)",
                 "months": len(s), "start": str(s.index[0].date()), "end": str(s.index[-1].date()),
                 "train_months": len(train), "test_months": h, "test_start": str(test.index[0].date())},
        "protocol_A_multi_step": table(preds_a),
        "protocol_B_one_step": table(preds_b),
        "sarima_selection_top5": [{"order": g["order"], "seasonal": g["seasonal"], "aic": round(g["aic"], 1)}
                                  for g in grid[:5]],
        "sarima_ljung_box": {f"lag_{k}": {"stat": round(float(r.lb_stat), 2), "p": round(float(r.lb_pvalue), 4)}
                             for k, r in lb.iterrows()},
        "lstm_epochs_trained": epochs, "lstm_diff_epochs_trained": epochs_d, "ljung_box_burn_in_months": burn,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open("results/metrics.json", "w") as f:
        json.dump(res, f, indent=1, default=str)
    pd.DataFrame(res["protocol_A_multi_step"]).to_csv("results/protocol_A_multi_step.csv", index=False)
    pd.DataFrame(res["protocol_B_one_step"]).to_csv("results/protocol_B_one_step.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(train.index[-120:], train.values[-120:], color="#555", lw=1.2, label="Training data")
    ax.plot(test.index, test.values, color="black", lw=1.6, label="Actual (test)")
    show = ["Seasonal naive + drift", name, "ARIMA(2,1,1) (original)", "LSTM on differences (recursive)"]
    for k, c in zip(show, ["#6b7280", "#1f6feb", "#d97706", "#7c3aed"]):
        ax.plot(test.index, preds_a[k], lw=1.4, color=c, label=f"{k}  (RMSE {core.rmse(test.values, preds_a[k]):.2f})")
    ax.axvline(test.index[0], color="#999", ls="--", lw=0.8)
    ax.set_title(f"Multi-step forecast of the last {h} months from the end of training")
    ax.set_ylabel("CO2 (ppm)")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/multistep_forecast_comparison.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    ta = res["protocol_A_multi_step"]
    ax.barh([r["model"] for r in ta][::-1], [r["RMSE_ppm"] for r in ta][::-1], color="#1f6feb")
    for i, r in enumerate(ta[::-1]):
        ax.text(r["RMSE_ppm"], i, f" {r['RMSE_ppm']:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Test RMSE (ppm), lower is better")
    ax.set_title("Protocol A: multi-step forecast error")
    fig.tight_layout()
    fig.savefig(f"{FIG}/multistep_rmse.png", dpi=150)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
