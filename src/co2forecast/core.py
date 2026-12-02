"""Data loading, baselines and metrics for the Mauna Loa CO2 forecasting study.

Everything here is light (numpy / pandas / statsmodels data) so it can be unit-tested in CI.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

SEASON = 12  # monthly data, yearly cycle


def load_monthly() -> pd.Series:
    """Weekly Mauna Loa CO2 (statsmodels' bundled copy, 1958-2001) averaged to month starts.

    Months with no weekly reading are filled by time interpolation between their
    neighbours. Only 5 of 526 months are filled; see the README limitations.
    """
    from statsmodels.datasets import co2

    raw = co2.load_pandas().data
    raw.index = pd.to_datetime(raw.index)
    s = raw["co2"].resample("MS").mean()
    s = s.interpolate(method="time")
    s.name = "co2_ppm"
    return s


def chronological_split(s: pd.Series, train_frac: float = 0.8) -> Tuple[pd.Series, pd.Series]:
    """First `train_frac` of the months for training, the rest for testing. No shuffling."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    n = int(len(s) * train_frac)
    return s.iloc[:n], s.iloc[n:]


# ---------- multi-step baselines (forecast the whole test horizon from the end of training) ----------

def naive(train: pd.Series, h: int) -> np.ndarray:
    """Repeat the last observed value."""
    return np.repeat(float(train.iloc[-1]), h)


def seasonal_naive(train: pd.Series, h: int, m: int = SEASON) -> np.ndarray:
    """Repeat the last observed season."""
    last = train.values[-m:]
    return np.array([last[i % m] for i in range(h)], dtype=float)


def seasonal_naive_drift(train: pd.Series, h: int, m: int = SEASON) -> np.ndarray:
    """Seasonal naive plus the average year-over-year change in the training data."""
    y = train.values
    yearly_change = (y[m:] - y[:-m]).mean()  # mean change per m steps
    base = seasonal_naive(train, h, m)
    return base + yearly_change * (np.arange(h) // m + 1)


# ---------- one-step-ahead baselines (each forecast may use all true values up to t-1) ----------

def one_step_naive(full: pd.Series, test_index: pd.Index) -> np.ndarray:
    return full.shift(1).loc[test_index].values


def one_step_seasonal_naive(full: pd.Series, test_index: pd.Index, m: int = SEASON) -> np.ndarray:
    return full.shift(m).loc[test_index].values


# ---------- metrics ----------

def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def make_windows(values: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    """Supervised windows: X[i] = values[i:i+lookback], y[i] = values[i+lookback]."""
    values = np.asarray(values, float)
    if len(values) <= lookback:
        raise ValueError("series shorter than lookback")
    X = np.stack([values[i:i + lookback] for i in range(len(values) - lookback)])
    return X, values[lookback:]
