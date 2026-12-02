import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from co2forecast import core  # noqa: E402

idx = pd.date_range("2000-01-01", periods=36, freq="MS")
# Trend of +1 per month plus a yearly pattern 0..11
SERIES = pd.Series(np.arange(36, dtype=float) + np.tile(np.arange(12, dtype=float), 3), index=idx)


def test_split_is_chronological_and_complete():
    tr, te = core.chronological_split(SERIES, 0.75)
    assert len(tr) == 27 and len(te) == 9
    assert tr.index.max() < te.index.min()
    assert len(tr) + len(te) == len(SERIES)


@pytest.mark.parametrize("frac", [0, 1, 1.5])
def test_split_rejects_bad_fraction(frac):
    with pytest.raises(ValueError):
        core.chronological_split(SERIES, frac)


def test_naive_and_seasonal_naive_use_only_training_data():
    tr = SERIES.iloc[:24]
    assert (core.naive(tr, 5) == tr.iloc[-1]).all()
    np.testing.assert_array_equal(core.seasonal_naive(tr, 14), np.r_[tr.values[-12:], tr.values[-12:-10]])


def test_seasonal_naive_drift_is_exact_on_trend_plus_season():
    tr, te = SERIES.iloc[:24], SERIES.iloc[24:]
    np.testing.assert_allclose(core.seasonal_naive_drift(tr, 12), te.values)


def test_one_step_baselines_shift_true_history():
    te_idx = SERIES.index[24:]
    np.testing.assert_array_equal(core.one_step_naive(SERIES, te_idx), SERIES.values[23:35])
    np.testing.assert_array_equal(core.one_step_seasonal_naive(SERIES, te_idx), SERIES.values[12:24])


def test_metrics():
    assert core.mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    assert core.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_windows_never_include_their_target():
    X, y = core.make_windows(np.arange(10.0), 3)
    assert X.shape == (7, 3)
    assert all(y[i] == X[i, -1] + 1 for i in range(len(y)))
    with pytest.raises(ValueError):
        core.make_windows(np.arange(3.0), 3)


def test_bundled_dataset_shape():
    pytest.importorskip("statsmodels")
    s = core.load_monthly()
    assert len(s) == 526 and s.isna().sum() == 0
    assert str(s.index[0].date()) == "1958-03-01" and str(s.index[-1].date()) == "2001-12-01"
