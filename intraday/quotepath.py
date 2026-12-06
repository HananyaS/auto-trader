"""Quote-path fills (§79-86) and the bar-vs-quote conservatism check (red-team H2).

Evaluation-set and holdout trades are filled on actual SIP quotes:
  entry   ask of the first quote at/after decision + latency; no fill if ask > decision ask +
          0.5 x decision spread (or if no quote arrives before the deadline)
  stop    triggered by the first trade <= stop (if ``trades`` given) else first bid <= stop
          (conservative proxy — red-team R2-13: the pull plan has no trade prints); fill at
          min(stop, bid at that time), never better than the stop
  target  triggered only by a trade strictly > target (or bid > target as the proxy); fill at
          the target (a resting limit)
  same instant stop & target -> stop; time/forced exit -> bid at the deadline
Halts: quotes absent during a halt; the first post-reopen quote decides (gap-through at bid).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BPS = 1e-4


@dataclass(frozen=True)
class QuoteFill:
    filled: bool
    entry: float = float("nan")
    exit: float = float("nan")
    exit_reason: str = "no_fill"
    exit_time: pd.Timestamp | None = None
    r: float = float("nan")  # net R (spread paid via bid/ask, fees subtracted)


def quote_path_fill(
    quotes: pd.DataFrame,
    *,
    decision_t: pd.Timestamp,
    stop: float,
    target: float,
    time_limit_min: int,
    t_exit: pd.Timestamp,
    latency_ms: int = 300,
    limit_spread_frac: float = 0.5,
    fee_bps: float = 5.0,
    trades: pd.DataFrame | None = None,
) -> QuoteFill:
    """Simulate one long trade on quotes (index = naive-ET ts; columns bid, ask)."""
    q = quotes.sort_index()
    before = q.loc[:decision_t]
    if before.empty:
        return QuoteFill(False)
    d_bid, d_ask = float(before["bid"].iloc[-1]), float(before["ask"].iloc[-1])
    limit = d_ask + limit_spread_frac * (d_ask - d_bid)
    deadline = min(decision_t + pd.Timedelta(minutes=time_limit_min), t_exit)
    arrive = decision_t + pd.Timedelta(milliseconds=latency_ms)
    after = q.loc[arrive:deadline]
    if after.empty:
        return QuoteFill(False)
    entry_ts, entry = after.index[0], float(after["ask"].iloc[0])
    if entry > limit or entry <= stop:
        return QuoteFill(False)
    risk = entry - stop

    path = q.loc[entry_ts:deadline].iloc[1:]  # quotes strictly after the entry quote
    if trades is not None and not trades.empty:
        tp = trades.sort_index().loc[entry_ts:deadline]
        tp = tp[tp.index > entry_ts]
        stop_ts = tp.index[tp["price"].to_numpy() <= stop]
        tgt_ts = tp.index[tp["price"].to_numpy() > target]
    else:
        stop_ts = path.index[path["bid"].to_numpy() <= stop]
        tgt_ts = path.index[path["bid"].to_numpy() > target]
    first_stop = stop_ts[0] if len(stop_ts) else None
    first_tgt = tgt_ts[0] if len(tgt_ts) else None

    if first_stop is not None and (first_tgt is None or first_stop <= first_tgt):
        bid_now = q.loc[:first_stop, "bid"]
        px = min(stop, float(bid_now.iloc[-1])) if len(bid_now) else stop
        reason, ts = "stop", first_stop
    elif first_tgt is not None:
        px, reason, ts = target, "target", first_tgt
    else:
        last = q.loc[:deadline]
        px = float(last["bid"].iloc[-1])
        reason = "forced" if deadline >= t_exit else "time"
        ts = last.index[-1]
    fees = (entry + px) * fee_bps * BPS
    return QuoteFill(True, entry, px, reason, ts, (px - entry) / risk - fees / risk)


def compare_fill_paths(bar_r: pd.Series, quote_r: pd.Series, *, tol: float = 0.02) -> dict:
    """H2 validation: on candidates filled on both paths, the bar path must not beat quotes.

    Returns mean/median differences (bar - quote) and the share of trades where the bar path is
    better by more than ``tol`` R; passes iff mean difference <= 0.
    """
    both = pd.concat({"bar": bar_r, "quote": quote_r}, axis=1).dropna()
    if both.empty:
        return {"n": 0, "passed": False}
    diff = both["bar"] - both["quote"]
    return {
        "n": int(len(both)),
        "mean_diff_r": float(diff.mean()),
        "median_diff_r": float(diff.median()),
        "frac_bar_better": float((diff > tol).mean()),
        "passed": bool(diff.mean() <= 0),
    }


def quotes_from_bars(bars: pd.DataFrame, spread_frac: float, *, per_bar: int = 4,
                     seed: int = 0) -> pd.DataFrame:
    """Synthetic NBBO consistent with 1-min bars (tests / synthetic end-to-end runs only)."""
    rng = np.random.default_rng(seed)
    rows, idx = [], []
    for ts, b in bars.iterrows():
        start = ts - pd.Timedelta(minutes=1)
        prices = np.linspace(b["open"], b["close"], per_bar) + rng.normal(0, 1e-6, per_bar)
        prices = np.clip(prices, b["low"], b["high"])
        for k, mid in enumerate(prices):
            half = mid * spread_frac / 2
            idx.append(start + pd.Timedelta(seconds=15 * k + 1))
            rows.append((mid - half, mid + half))
    return pd.DataFrame(rows, columns=["bid", "ask"], index=pd.DatetimeIndex(idx))
