"""Synthetic minute-bar market for pipeline tests and planted-signal power runs (§3 D).

Produces end-stamped naive-ET 1-min bars for a session (red-team R2-1 convention). Pure numpy
random walk with optional drift; nothing here is fit to real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday.session import Session


def session_bars(
    sess: Session,
    *,
    start_price: float = 20.0,
    vol_per_min: float = 0.002,
    drift_per_min: float = 0.0,
    base_volume: float = 20_000.0,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int((sess.close - sess.open) / pd.Timedelta(minutes=1))
    rets = rng.normal(drift_per_min, vol_per_min, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    wick = np.abs(rng.normal(0, vol_per_min / 2, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    volume = base_volume * rng.lognormal(0, 0.5, n)
    idx = pd.date_range(sess.open + pd.Timedelta(minutes=1), periods=n, freq="1min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


def feature_book(
    n_days: int = 140,
    per_day: int = 30,
    *,
    signal: float = 0.0,
    cost_r: float = 0.1,
    nan_frac: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Candidates with features for GBM runs. P(win) = sigmoid(-0.7 + signal * x1); x2 is noise.

    Win -> r_gross = +2 (target), loss -> -1 (stop); ``r`` is net of a constant ``cost_r``.
    """
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    p = 1 / (1 + np.exp(-(-0.7 + signal * x1)))
    win = rng.random(n) < p
    r_gross = np.where(win, 2.0, -1.0)
    df = pd.DataFrame(
        {
            "day": np.repeat(np.arange(n_days), per_day),
            "tod_bucket": np.tile(np.arange(per_day) % 12, n_days),
            "x1": x1,
            "x2": x2,
            "r_gross": r_gross,
            "r": r_gross - cost_r,
            "cost_r": cost_r,
            "cost_r_ex_ante": cost_r,
        }
    )
    if nan_frac:
        df.loc[rng.random(n) < nan_frac, "x2"] = np.nan
    return df


def candidate_book(
    n_days: int = 200,
    per_day: int = 20,
    *,
    edge_r: float = 0.0,
    noise_sd: float = 1.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Labelled-candidate book at the R level (fast; for sort/PASS power runs).

    ``score`` is a candidate feature; when ``edge_r`` > 0 the top-decile-by-score candidates get
    +edge_r mean R (a planted rule), everything else is pure noise around a small negative mean
    (costs). Days are trading-day integers.
    """
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day = np.repeat(np.arange(n_days), per_day)
    score = rng.normal(0, 1, n)
    r = rng.normal(-0.05, noise_sd, n)
    if edge_r:
        top = score >= np.quantile(score, 0.9)
        r[top] += edge_r
    return pd.DataFrame({"day": day, "score": score, "r": r})
