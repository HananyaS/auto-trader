"""Candidate->label pipeline: R2-1 timestamp convention, strict target, gap-through, costs."""

import numpy as np
import pandas as pd
import pytest

from intraday.features import FEATURE_REGISTRY
from intraday.labeling import triple_barrier
from intraday.pipeline import label_name_day, to_end_stamped_et
from intraday.session import candidate_times, session
from intraday.synth import session_bars

T = pd.Timestamp


def test_to_end_stamped_et():
    utc = pd.DataFrame(
        {"close": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2021-01-04 14:30", "2021-01-04 14:31"], tz="UTC"),
    )
    et = to_end_stamped_et(utc)
    assert list(et.index) == [T("2021-01-04 09:31"), T("2021-01-04 09:32")]
    assert et.index.tz is None


def _bars(rows, start="2021-01-04 09:35"):
    idx = pd.date_range(start, periods=len(rows), freq="1min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_bar_at_decision_time_is_not_monitored():
    """R2-1: the bar stamped t (already closed at decision) must not trigger a barrier."""
    bars = _bars([(100, 105, 100, 104), (100, 100.5, 99.5, 100.2)])  # 09:35 huge, 09:36 flat
    lab = triple_barrier(bars, T("2021-01-04 09:35"), 100.0, 99.0, 102.0,
                         time_limit_min=1, t_exit=T("2021-01-04 15:55"))
    assert lab.exit_reason == "time"


def test_target_requires_print_strictly_through():
    bars = _bars([(100, 102.0, 99.5, 101.0)], start="2021-01-04 09:36")
    lab = triple_barrier(bars, T("2021-01-04 09:35"), 100.0, 99.0, 102.0,
                         time_limit_min=1, t_exit=T("2021-01-04 15:55"))
    assert lab.exit_reason != "target"


def test_gap_through_stop_fills_at_worse_open():
    bars = _bars([(98.0, 98.5, 97.5, 98.0)], start="2021-01-04 09:36")
    lab = triple_barrier(bars, T("2021-01-04 09:35"), 100.0, 99.0, 102.0,
                         time_limit_min=5, t_exit=T("2021-01-04 15:55"))
    assert lab.exit_reason == "stop"
    assert lab.exit_price == pytest.approx(98.0)
    assert lab.outcome_r == pytest.approx(-2.0)


@pytest.fixture(scope="module")
def labelled():
    s = session("2021-01-04")
    bars = session_bars(s, seed=7)
    return s, label_name_day(bars, s, "SYN", prior_daily_atr14=0.8)


def test_label_name_day_end_to_end(labelled):
    s, df = labelled
    assert len(df) == len(candidate_times(s, 60))
    assert (df["exit_time"] <= s.t_exit).all()
    assert (df["entry_time"] + pd.Timedelta(minutes=60) <= s.t_exit).all()
    assert df["r"].notna().all()
    assert (df["r"] < df["r_gross"]).all()  # costs always subtract
    assert (df["stop"] < df["entry_price"]).all() and (df["target"] > df["entry_price"]).all()
    assert set(FEATURE_REGISTRY) <= set(df.columns)
    assert set(df["exit_reason"]) <= {"stop", "target", "time", "forced"}


def test_cost_in_r_reported(labelled):
    """R2-5: per-trade cost in R is explicit so the cost/risk burden is visible."""
    _, df = labelled
    assert np.allclose(df["r_gross"] - df["r"], df["cost_r"])
    assert (df["cost_r"] > 0).all()


def test_r_units_consistent(labelled):
    _, df = labelled
    tgt = df[df["exit_reason"] == "target"]
    if len(tgt):
        assert np.allclose(tgt["r_gross"], 2.0)
    stp = df[df["exit_reason"] == "stop"]
    if len(stp):
        assert (stp["r_gross"] <= -1.0 + 1e-9).all()
