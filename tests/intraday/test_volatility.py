"""H1: daily ATR(14) used for the barrier scale must exclude the current in-play day."""

import numpy as np
import pandas as pd
import pytest

from intraday.volatility import atr_source, prior_day_atr


def _daily(n=30, seed=0):
    rng = np.random.default_rng(seed)
    close = 50 + np.cumsum(rng.normal(0, 1, n))
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0, "close": close}, index=idx
    )


def test_atr_source_is_causal():
    d = _daily()
    day = d.index[20]
    base = prior_day_atr(d).loc[day]
    assert np.isfinite(base)

    # Inject a huge range on the CURRENT day: the scale used at that day must not change.
    d2 = d.copy()
    d2.loc[day, "high"] = d2.loc[day, "close"] + 50
    d2.loc[day, "low"] = d2.loc[day, "close"] - 50
    assert prior_day_atr(d2).loc[day] == pytest.approx(base)

    # Deleting all data after day-1 must also leave the value unchanged.
    truncated = d.loc[:day]
    assert prior_day_atr(truncated).loc[day] == pytest.approx(base)


def test_atr_source_formula():
    # OR range dominates
    assert atr_source(101.0, 99.0, 7.8) == pytest.approx(2.0)
    # daily-scaled term dominates: 0.5 * 78 / sqrt(78)
    assert atr_source(100.1, 100.0, 78.0) == pytest.approx(0.5 * 78 / np.sqrt(78))
    # missing prior ATR -> falls back to OR range
    assert atr_source(101.0, 100.0, float("nan")) == pytest.approx(1.0)
