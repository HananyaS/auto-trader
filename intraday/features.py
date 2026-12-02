"""Causal intraday features + the causality test (§90, §94; red-team H4, L1).

Every feature at time t depends only on bars with index <= t. The ``causality_ok`` utility is the
runnable guard: recompute a feature on the series truncated at t and require it equals the
full-series value at t (NaN-aware, within tol), at a sample of t including early-session boundaries
where lookbacks are not yet available (those are NaN, never back-filled from the prior session).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from intraday.config import PARAMS


def vwap_distance(bars: pd.DataFrame) -> pd.Series:
    """(close - session VWAP) / close; VWAP cumulative from session open (causal)."""
    cum_pv = (bars["close"] * bars["volume"]).cumsum()
    cum_v = bars["volume"].cumsum().replace(0, np.nan)
    vwap = cum_pv / cum_v
    return (bars["close"] - vwap) / bars["close"]


def _or_levels(bars: pd.DataFrame, or_min: int) -> tuple[float, float]:
    window = bars.iloc[:or_min]
    return float(window["high"].max()), float(window["low"].min())


def or_high_distance(bars: pd.DataFrame, or_min: int = PARAMS.opening_range_min) -> pd.Series:
    orh, _ = _or_levels(bars, or_min)
    out = (bars["close"] - orh) / bars["close"]
    out.iloc[: or_min - 1] = np.nan  # OR unknown until the or_min-th bar completes
    return out


def or_low_distance(bars: pd.DataFrame, or_min: int = PARAMS.opening_range_min) -> pd.Series:
    _, orl = _or_levels(bars, or_min)
    out = (bars["close"] - orl) / bars["close"]
    out.iloc[: or_min - 1] = np.nan
    return out


def ret(bars: pd.DataFrame, k: int) -> pd.Series:
    """k-minute return; NaN for the first k bars (lookback not yet available)."""
    return bars["close"].pct_change(k)


def realized_vol(bars: pd.DataFrame, window: int = 15) -> pd.Series:
    return bars["close"].pct_change().rolling(window).std()


def time_of_day(bars: pd.DataFrame) -> pd.Series:
    minutes = (bars.index - bars.index[0]) / pd.Timedelta(minutes=1)
    return pd.Series(np.asarray(minutes, dtype=float), index=bars.index)


# name -> (family, callable). POC v1 is price/quote only (red-team L1).
FEATURE_REGISTRY: dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]] = {
    "vwap_distance": ("price", vwap_distance),
    "or_high_distance": ("price", or_high_distance),
    "or_low_distance": ("price", or_low_distance),
    "ret_1": ("price", lambda b: ret(b, 1)),
    "ret_5": ("price", lambda b: ret(b, 5)),
    "ret_15": ("price", lambda b: ret(b, 15)),
    "realized_vol_15": ("price", lambda b: realized_vol(b, 15)),
    "time_of_day": ("price", time_of_day),
}


def causality_ok(
    fn: Callable[[pd.DataFrame], pd.Series],
    bars: pd.DataFrame,
    sample_ts: list[pd.Timestamp],
    *,
    tol: float = 1e-9,
) -> bool:
    """True iff recomputing ``fn`` truncated at each t equals the full-series value at t."""
    full = fn(bars)
    for t in sample_ts:
        trunc = fn(bars.loc[:t])
        a, b = full.loc[t], trunc.loc[t]
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) != pd.isna(b) or abs(float(a) - float(b)) > tol:
            return False
    return True
