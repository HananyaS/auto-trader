"""§64-68 session rules: NYSE calendar, half-days, T_exit, candidate grid never past T_exit."""

import pandas as pd
import pytest

from intraday.session import candidate_times, is_session, session

T = pd.Timestamp


def test_regular_session():
    s = session("2021-01-04")
    assert s.open == T("2021-01-04 09:30") and s.close == T("2021-01-04 16:00")
    assert s.t_exit == T("2021-01-04 15:55")
    assert not s.is_half_day and s.n_5min_bars == 78


def test_half_day_session():
    s = session("2021-11-26")  # day after Thanksgiving
    assert s.close == T("2021-11-26 13:00") and s.t_exit == T("2021-11-26 12:55")
    assert s.is_half_day and s.n_5min_bars == 42


def test_holiday_is_not_a_session():
    assert not is_session("2021-11-25")
    with pytest.raises(ValueError):
        session("2021-11-25")


@pytest.mark.parametrize(
    "limit,last", [(30, "15:00"), (60, "14:55"), (120, "13:55")]
)
def test_candidate_grid_regular(limit, last):
    s = session("2021-01-04")
    grid = candidate_times(s, limit)
    assert grid[0] == T("2021-01-04 09:35")
    assert grid[-1] == T(f"2021-01-04 {last}")
    assert all((g - grid[0]) % pd.Timedelta(minutes=5) == pd.Timedelta(0) for g in grid)
    assert all(g + pd.Timedelta(minutes=limit) <= s.t_exit for g in grid)


def test_candidate_grid_half_day():
    s = session("2021-11-26")
    grid = candidate_times(s, 60)
    assert grid[-1] == T("2021-11-26 11:55")
    assert all(g + pd.Timedelta(minutes=60) <= s.t_exit for g in grid)
