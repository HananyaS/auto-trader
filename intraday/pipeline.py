"""Candidate -> label pipeline for one in-play name-day (§3: candidates, labels, fills, costs).

Bars must be end-stamped naive-ET 1-min bars (see ``session`` docstring, red-team R2-1). For each
candidate time t (5-min close) on the grid:
  entry (modeled ask) = close_t * (1 + spread/2)
  stop   = entry - stop_mult * ATR_source;  target = entry + target_r * (entry - stop)
  label  = triple-barrier on bars stamped > t, truncated at T_exit
  r_net  = r_gross - (exit half-spread + fees both sides) / risk
Features are read from full-day causal series at t (valid because every registered feature passes
``causality_ok``). Latency (300 ms) is not representable on minute bars; it is modeled on the
quote-sample path (§3 Fills) — the bar path is validated conservative against it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from intraday.benchmarks import benchmark_flags
from intraday.config import PARAMS
from intraday.features import FEATURE_REGISTRY
from intraday.labeling import triple_barrier
from intraday.session import ET, Session, candidate_times
from intraday.volatility import atr_source

BPS = 1e-4


def to_end_stamped_et(bars_utc_start: pd.DataFrame, bar_minutes: int = 1) -> pd.DataFrame:
    """Alpaca-style start-stamped UTC bars -> end-stamped naive US/Eastern bars (R2-1)."""
    out = bars_utc_start.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    out.index = (idx + pd.Timedelta(minutes=bar_minutes)).tz_convert(ET).tz_localize(None)
    return out


def default_spread_frac(price: float, tod_min: float, rvol5: float) -> float:
    """UNCALIBRATED conservative placeholder until the quote calibration sample exists (§77-78).

    Wider for low prices and the first 15 minutes; floor 5 bps, cap 5%.
    """
    base = max(0.0005, 0.02 / max(price, 0.01))
    if tod_min < 15:
        base *= 1.5
    return float(min(base, 0.05))


def opening_range(bars: pd.DataFrame, sess: Session, minutes: int = PARAMS.opening_range_min):
    w = bars[(bars.index > sess.open) & (bars.index <= sess.open + pd.Timedelta(minutes=minutes))]
    if w.empty:
        return float("nan"), float("nan")
    return float(w["high"].max()), float(w["low"].min())


def label_name_day(
    bars: pd.DataFrame,
    sess: Session,
    symbol: str,
    prior_daily_atr14: float,
    *,
    rvol5: float = float("nan"),
    stop_mult: float = PARAMS.stop_atr_mult,
    target_r: float = PARAMS.target_r_mult,
    time_limit_min: int = PARAMS.time_limit_min,
    fee_bps: float = PARAMS.fee_bps_per_side,
    spread_frac_fn: Callable[[float, float, float], float] = default_spread_frac,
    stop_spread_mult: float | None = None,
) -> pd.DataFrame:
    """Return one row per candidate with features, gross/net R, and exit diagnostics.

    Stop exits pay a widened spread (stop-event tail, §76): ``stop_spread_mult`` if given, else
    the fitted ``SpreadModel.stop_tail_mult``, else a conservative uncalibrated 2.0.
    """
    tail = (
        stop_spread_mult
        if stop_spread_mult is not None
        else float(getattr(spread_frac_fn, "stop_tail_mult", 2.0))
    )
    day_bars = bars[(bars.index > sess.open) & (bars.index <= sess.close)]
    if day_bars.empty:
        return pd.DataFrame()
    orh, orl = opening_range(day_bars, sess)
    if not np.isfinite(orh):
        return pd.DataFrame()
    scale = atr_source(orh, orl, prior_daily_atr14, bars_per_session=sess.n_5min_bars)
    if scale <= 0:
        return pd.DataFrame()

    feats = {name: fn(day_bars) for name, (_fam, fn) in FEATURE_REGISTRY.items()}
    times = candidate_times(sess, time_limit_min)
    bms = benchmark_flags(day_bars, sess, times)
    rows = []
    for t in times:
        upto = day_bars.loc[:t]
        if upto.empty:
            continue
        close_t = float(upto["close"].iloc[-1])
        tod = (t - sess.open) / pd.Timedelta(minutes=1)
        spread = spread_frac_fn(close_t, tod, rvol5)
        entry = close_t * (1 + spread / 2)
        stop = entry - stop_mult * scale
        if stop <= 0:
            continue
        risk = entry - stop
        target = entry + target_r * risk
        lab = triple_barrier(
            day_bars, t, entry, stop, target, time_limit_min=time_limit_min, t_exit=sess.t_exit
        )
        exit_cost = lab.exit_price * spread / 2 if np.isfinite(lab.exit_price) else 0.0
        if lab.exit_reason == "stop":
            exit_cost *= tail
        fees = (entry + (lab.exit_price if np.isfinite(lab.exit_price) else entry)) * fee_bps * BPS
        row = {
            "symbol": symbol,
            "day": sess.day,
            "entry_time": t,
            "exit_time": lab.exit_time,
            "entry_price": entry,
            "stop": stop,
            "target": target,
            "risk": risk,
            "spread_frac": spread,
            "r_gross": lab.outcome_r,
            "r": lab.outcome_r - (exit_cost + fees) / risk,
            "cost_r": (exit_cost + fees) / risk,  # R2-5 diagnostic: cost per trade in R
            # knowable at decision time (entry spread + both-side fees at entry price) — the
            # only cost the entry gate may use (ex-post cost_r depends on the exit price)
            "cost_r_ex_ante": (entry * spread / 2 + 2 * entry * fee_bps * BPS) / risk,
            "exit_reason": lab.exit_reason,
            "same_bar_both": lab.same_bar_both,
            "tod_bucket": int(tod // 30),
            "volume_5m": float(upto["volume"].iloc[-5:].sum()),
        }
        for name, series in feats.items():
            row[name] = float(series.loc[:t].iloc[-1])
        for col in bms.columns:
            row[col] = bool(bms.at[t, col])
        rows.append(row)
    return pd.DataFrame(rows)
