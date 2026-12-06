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
from intraday.labeling import triple_barrier_arrays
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


# Declared label family (§74): stop multiple x time limit. Primary = (1.0, 60).
CONFIG_FAMILY: list[tuple[float, int]] = [
    (sm, tl) for sm in PARAMS.stop_mult_family for tl in PARAMS.time_limit_family
]
PRIMARY_CONFIG: tuple[float, int] = (PARAMS.stop_atr_mult, PARAMS.time_limit_min)


def config_name(stop_mult: float, time_limit_min: int) -> str:
    return f"s{stop_mult:g}_t{time_limit_min}"


def cum_vol_profile(prior_session_bars: list[pd.DataFrame], prior_opens: list[pd.Timestamp]):
    """Mean cumulative volume by minute-since-open over prior sessions (for RVOL-by-TOD).

    Built only from sessions before the in-play day, so the feature stays causal.
    """
    curves = []
    for bars, op in zip(prior_session_bars, prior_opens, strict=True):
        if bars is None or bars.empty:
            continue
        minutes = ((bars.index - op) / pd.Timedelta(minutes=1)).astype(int)
        cv = pd.Series(bars["volume"].cumsum().to_numpy(), index=minutes)
        cv = cv[~cv.index.duplicated(keep="last")]
        curves.append(cv.reindex(range(1, 391)).ffill())
    if not curves:
        return None
    return pd.concat(curves, axis=1).mean(axis=1)


def halted_at(idx: np.ndarray, t: np.datetime64, gap_min: int) -> bool:
    """No print in the last ``gap_min`` minutes => treated as halted/not trading (no entry)."""
    pos = int(np.searchsorted(idx, t, side="right")) - 1
    if pos < 0:
        return True
    return (t - idx[pos]) >= np.timedelta64(gap_min, "m")


def label_name_day(
    bars: pd.DataFrame,
    sess: Session,
    symbol: str,
    prior_daily_atr14: float,
    *,
    rvol5: float = float("nan"),
    prior_close: float = float("nan"),
    vol_profile: pd.Series | None = None,
    configs: list[tuple[float, int]] | None = None,
    stop_mult: float = PARAMS.stop_atr_mult,
    target_r: float = PARAMS.target_r_mult,
    time_limit_min: int = PARAMS.time_limit_min,
    fee_bps: float = PARAMS.fee_bps_per_side,
    spread_frac_fn: Callable[[float, float, float], float] = default_spread_frac,
    stop_spread_mult: float | None = None,
    halt_gap_min: int = 5,
) -> pd.DataFrame:
    """One row per (candidate, label config) with features, gross/net R and exit diagnostics.

    ``configs`` defaults to a single (stop_mult, time_limit_min); pass ``CONFIG_FAMILY`` for the
    declared 9-config family. Stop exits pay the stop-event spread tail (§76): ``stop_spread_mult``
    if given, else a fitted ``SpreadModel.stop_tail_mult``, else a conservative 2.0. No entry when
    the stock hasn't printed in ``halt_gap_min`` minutes (LULD halt / not trading, §86); positions
    spanning a halt exit at the first post-reopen bar (gap-through rule).
    """
    configs = configs or [(stop_mult, time_limit_min)]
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

    idx = day_bars.index.to_numpy()
    o, h, lo, c = (day_bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    vol = day_bars["volume"].to_numpy(dtype=float)
    cumvol = np.cumsum(vol)
    feat_arrays = {
        name: fn(day_bars).to_numpy(dtype=float) for name, (_fam, fn) in FEATURE_REGISTRY.items()
    }
    gap = (float(o[0]) / prior_close - 1.0) if np.isfinite(prior_close) and prior_close > 0 \
        else float("nan")
    t_exit = np.datetime64(sess.t_exit)

    rows = []
    for sm, tl in configs:
        times = candidate_times(sess, tl)
        bms = benchmark_flags(day_bars, sess, times)
        for t in times:
            t64 = np.datetime64(t)
            pos = int(np.searchsorted(idx, t64, side="right")) - 1
            if pos < 0 or halted_at(idx, t64, halt_gap_min):
                continue
            close_t = float(c[pos])
            tod = (t - sess.open) / pd.Timedelta(minutes=1)
            spread = spread_frac_fn(close_t, tod, rvol5)
            entry = close_t * (1 + spread / 2)
            stop = entry - sm * scale
            if stop <= 0:
                continue
            risk = entry - stop
            target = entry + target_r * risk
            deadline = min(t64 + np.timedelta64(tl, "m"), t_exit)
            lab = triple_barrier_arrays(idx, o, h, lo, c, t64, entry, stop, target, deadline,
                                        t_exit)
            exit_cost = lab.exit_price * spread / 2
            if lab.exit_reason == "stop":
                exit_cost *= tail
            fees = (entry + lab.exit_price) * fee_bps * BPS
            minute = int(round(tod))
            prof = (
                float(vol_profile.get(minute, np.nan)) if vol_profile is not None else np.nan
            )
            row = {
                "symbol": symbol,
                "day": sess.day,
                "config": config_name(sm, tl),
                "stop_mult": sm,
                "time_limit_min": tl,
                "entry_time": t,
                "exit_time": lab.exit_time,
                "entry_price": entry,
                "stop": stop,
                "target": target,
                "risk": risk,
                "spread_frac": spread,
                "r_gross": lab.outcome_r,
                # mid-to-mid, no spread/fees: the only R the "pre-cost structure" test may use
                "r_precost": (lab.exit_price - close_t) / risk,
                "r": lab.outcome_r - (exit_cost + fees) / risk,
                "cost_r": (exit_cost + fees) / risk,  # R2-5 diagnostic: cost per trade in R
                # decision-time cost (entry spread + both-side fees): the only cost the gate uses
                "cost_r_ex_ante": (entry * spread / 2 + 2 * entry * fee_bps * BPS) / risk,
                "exit_reason": lab.exit_reason,
                "same_bar_both": lab.same_bar_both,
                "tod_bucket": int(tod // 30),
                "volume_5m": float(vol[max(0, pos - 4): pos + 1].sum()),
                # context features (causal: known at or before t)
                "gap": gap,
                "quoted_spread": spread,
                "rvol_tod": float(cumvol[pos] / prof) if prof and np.isfinite(prof) else np.nan,
                "rvol5": rvol5,
            }
            for name, arr in feat_arrays.items():
                row[name] = float(arr[pos])
            for col in bms.columns:
                row[col] = bool(bms.at[t, col])
            rows.append(row)
    return pd.DataFrame(rows)
