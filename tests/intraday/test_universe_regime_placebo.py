"""M3 (in-play needs full baseline history), M2 (exactly one ex-ante regime per day), placebos."""

import numpy as np
import pandas as pd

from intraday.placebos import random_entry_outcomes, shuffle_labels_within_bucket
from intraday.regime import REGIMES, regime_labels, vix_tercile_thresholds
from intraday.universe import is_in_play, rvol5, select_in_play


def test_short_history_excluded():
    vol = pd.Series([1000.0] * 10 + [50_000.0])  # only 10 prior sessions, then a spike
    r = rvol5(vol, window=14)
    assert np.isnan(r.iloc[-1])
    assert not is_in_play(r.iloc[-1], gap=0.10)


def test_in_play_rules():
    vol = pd.Series([1000.0] * 20 + [6000.0])
    r = rvol5(vol, window=14).iloc[-1]
    assert r == 6.0
    assert is_in_play(r, gap=0.0)  # RVOL5 >= 5
    assert is_in_play(2.5, gap=0.05)  # gap >= 4% and RVOL5 >= 2
    assert not is_in_play(2.5, gap=0.02)
    assert not is_in_play(1.5, gap=0.10)


def test_select_in_play_filters_and_caps():
    table = pd.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(40)] + ["PENNY", "NEW"],
            "prior_close": [10.0] * 40 + [1.5, 10.0],
            "rvol5": list(np.linspace(5, 20, 40)) + [50.0, float("nan")],
            "gap": [0.0] * 42,
        }
    )
    sel = select_in_play(table)
    assert len(sel) == 30
    assert "PENNY" not in set(sel["symbol"]) and "NEW" not in set(sel["symbol"])
    assert sel["rvol5"].is_monotonic_decreasing


def test_each_day_one_regime():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.uniform(10, 40, 500))
    th = vix_tercile_thresholds(ref)
    days = pd.Series(rng.uniform(8, 45, 100), index=pd.bdate_range("2022-01-03", periods=100))
    labels = regime_labels(days, th)
    assert len(labels) == len(days)
    assert set(labels.unique()) <= set(REGIMES)
    assert len(REGIMES) == 3


def _trades(seed=0):
    rng = np.random.default_rng(seed)
    n = 300
    return pd.DataFrame(
        {
            "day": np.repeat(np.arange(30), 10),
            "tod_bucket": np.tile(np.repeat([0, 1], 5), 30),
            "r": rng.normal(0, 1, n),
        }
    )


def test_label_shuffle_preserves_bucket_marginals():
    t = _trades()
    s = shuffle_labels_within_bucket(t)
    for _, g in t.groupby(["day", "tod_bucket"]):
        assert sorted(g["r"]) == sorted(s.loc[g.index, "r"])
    assert not np.allclose(t["r"], s["r"])


def test_random_entry_draws_from_same_day():
    t = _trades()
    s = random_entry_outcomes(t)
    for _day, g in t.groupby("day"):
        assert set(s.loc[g.index, "r"]) <= set(g["r"])
