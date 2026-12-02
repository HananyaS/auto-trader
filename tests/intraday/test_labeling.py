"""Triple-barrier labeling + H2 (same-bar tie-break rate) + M1 (label uniqueness)."""

import pandas as pd
import pytest

from intraday.labeling import (
    LabelResult,
    average_uniqueness,
    same_bar_both_rate,
    triple_barrier,
)

T0 = pd.Timestamp("2021-01-04 09:35")
T_EXIT = pd.Timestamp("2021-01-04 15:55")


def _bars(highs, lows, closes, start="2021-01-04 09:36"):
    idx = pd.date_range(start, periods=len(highs), freq="1min")
    return pd.DataFrame({"high": highs, "low": lows, "close": closes}, index=idx)


def test_target_hit():
    bars = _bars([100.5, 101.0, 102.1], [99.6, 99.8, 100.5], [100.2, 100.8, 102.0])
    lab = triple_barrier(bars, T0, 100.0, 99.0, 102.0, time_limit_min=60, t_exit=T_EXIT)
    assert lab.exit_reason == "target" and lab.outcome_r == pytest.approx(2.0)


def test_stop_hit():
    bars = _bars([100.4, 100.2], [99.5, 98.9], [100.0, 99.0])
    lab = triple_barrier(bars, T0, 100.0, 99.0, 102.0, time_limit_min=60, t_exit=T_EXIT)
    assert lab.exit_reason == "stop" and lab.outcome_r == -1.0


def test_same_bar_both_is_stop():
    bars = _bars([102.5], [98.5], [100.0])
    lab = triple_barrier(bars, T0, 100.0, 99.0, 102.0, time_limit_min=60, t_exit=T_EXIT)
    assert lab.exit_reason == "stop" and lab.same_bar_both


def test_time_exit_and_forced_exit():
    bars = _bars([100.5] * 10, [99.5] * 10, [100.3] * 10)
    lab = triple_barrier(bars, T0, 100.0, 99.0, 102.0, time_limit_min=5, t_exit=T_EXIT)
    assert lab.exit_reason == "time" and lab.outcome_r == pytest.approx(0.3)
    forced = triple_barrier(
        bars, T0, 100.0, 99.0, 102.0, time_limit_min=60, t_exit=pd.Timestamp("2021-01-04 09:40")
    )
    assert forced.exit_reason == "forced"
    assert forced.exit_time <= pd.Timestamp("2021-01-04 09:40")


def test_label_never_runs_past_forced_exit():
    bars = _bars([100.5] * 60, [99.5] * 60, [100.0] * 60)
    t_exit = pd.Timestamp("2021-01-04 09:50")
    lab = triple_barrier(bars, T0, 100.0, 99.0, 102.0, time_limit_min=120, t_exit=t_exit)
    assert lab.exit_time <= t_exit


def test_same_bar_both_barriers_rate():
    """H2 diagnostic: the bar-resolution tie-break rate is measured and bounded (< 0.20)."""
    labs = [LabelResult(-1.0, "stop", T0, True)] + [LabelResult(2.0, "target", T0, False)] * 9
    rate = same_bar_both_rate(labs)
    assert rate == pytest.approx(0.1)
    assert rate < 0.20


def test_label_uniqueness_reported():
    """M1: overlapping labels reduce uniqueness; disjoint labels are fully unique."""
    t = lambda m: pd.Timestamp("2021-01-04 09:30") + pd.Timedelta(minutes=m)  # noqa: E731
    disjoint = pd.DataFrame(
        {"symbol": "A", "day": "d1", "entry_time": [t(5), t(30)], "exit_time": [t(20), t(45)]}
    )
    overlap = pd.DataFrame(
        {"symbol": "A", "day": "d1", "entry_time": [t(5), t(10)], "exit_time": [t(60), t(65)]}
    )
    assert average_uniqueness(disjoint) == pytest.approx(1.0)
    assert average_uniqueness(overlap) == pytest.approx(0.5)
