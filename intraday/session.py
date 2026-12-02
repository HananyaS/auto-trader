"""Session rules (§64-68): NYSE calendar, half-days, forced exit, candidate grid.

Timestamp convention (red-team R2-1): all intraday bars are **end-stamped, tz-naive US/Eastern**
— the 1-min bar covering 09:30-09:31 is stamped 09:31. A decision at t uses bars stamped <= t;
monitoring after entry uses bars stamped > t. Alpaca returns start-stamped UTC bars; convert with
``pipeline.to_end_stamped_et`` before anything else touches them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from intraday.config import PARAMS

ET = "America/New_York"


@lru_cache(maxsize=1)
def _xnys():
    import exchange_calendars as xc

    return xc.get_calendar("XNYS")


@dataclass(frozen=True)
class Session:
    day: pd.Timestamp  # session date (midnight, naive)
    open: pd.Timestamp  # naive ET
    close: pd.Timestamp  # naive ET
    is_half_day: bool
    n_5min_bars: int  # 78 regular, fewer on half-days (used in the ATR sqrt scaling)

    @property
    def t_exit(self) -> pd.Timestamp:
        return self.close - pd.Timedelta(minutes=PARAMS.forced_exit_offset_min)


def is_session(day) -> bool:
    return bool(_xnys().is_session(pd.Timestamp(day).normalize()))


def session(day) -> Session:
    d = pd.Timestamp(day).normalize()
    cal = _xnys()
    if not cal.is_session(d):
        raise ValueError(f"{d.date()} is not an NYSE session")
    o = cal.session_open(d).tz_convert(ET).tz_localize(None)
    c = cal.session_close(d).tz_convert(ET).tz_localize(None)
    minutes = int((c - o) / pd.Timedelta(minutes=1))
    return Session(d, o, c, minutes < 390, minutes // 5)


def sessions_between(start, end) -> list[pd.Timestamp]:
    return list(_xnys().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end)))


def candidate_times(sess: Session, time_limit_min: int) -> list[pd.Timestamp]:
    """5-min bar closes from open+5m up to min(15:00, T_exit - time_limit) inclusive (§68).

    Guarantees no label of this config can run past the forced exit.
    """
    first = sess.open + pd.Timedelta(minutes=5)
    cap_1500 = sess.day + pd.Timedelta(hours=15)
    last = min(cap_1500, sess.t_exit - pd.Timedelta(minutes=time_limit_min))
    if last < first:
        return []
    return list(pd.date_range(first, last, freq="5min"))
