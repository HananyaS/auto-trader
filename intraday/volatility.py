"""Volatility / ATR source for the triple-barrier (§70-72).

The in-play day's volatility scale:
    ATR_source = max(OR5_high - OR5_low, 0.5 * dailyATR14 / sqrt(bars_per_session))
where dailyATR14 uses only sessions <= D-1 (red-team H1: never the current in-play day's
full-day range, which is future information at an intraday candle).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_atr(daily_ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR on daily bars. Value at day D includes day D (not yet causal)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    prev_close = daily_ohlc["close"].shift(1)
    tr = pd.concat(
        [
            daily_ohlc["high"] - daily_ohlc["low"],
            (daily_ohlc["high"] - prev_close).abs(),
            (daily_ohlc["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def prior_day_atr(daily_ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Causal daily ATR: value at day D uses only sessions <= D-1 (shift by one)."""
    return daily_atr(daily_ohlc, period).shift(1)


def atr_source(
    or_high: float,
    or_low: float,
    prior_daily_atr14: float,
    *,
    bars_per_session: int = 78,
) -> float:
    """The 5-min volatility scale for a day's barriers.

    ``prior_daily_atr14`` must already be the sessions<=D-1 value (use ``prior_day_atr``).
    """
    if not np.isfinite(prior_daily_atr14):
        intraday_scale = 0.0
    else:
        intraday_scale = 0.5 * prior_daily_atr14 / np.sqrt(bars_per_session)
    return float(max(or_high - or_low, intraday_scale))
