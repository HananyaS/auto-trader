"""§3 E benchmarks (ORB 5/15 min, VWAP reclaim) and §3 F robustness perturbations.

Benchmarks are flags on the candidate grid so the same labeled candidates can be scored by rule;
each benchmark's evaluation is a logged trial (family ``benchmarks``). Robustness variants perturb
pre-registered parameters by ±20-30%; each variant run is a logged trial
(family ``robustness_perturbations``) and counts toward the DSR trial total.
"""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pandas as pd

from intraday.config import POCParams
from intraday.session import Session


def orb_flags(bars: pd.DataFrame, sess: Session, times, or_minutes: int) -> list[bool]:
    """True at the FIRST candidate time whose close breaks above the ``or_minutes`` opening range.

    Uses only bars stamped <= t; candidates before the range completes are False.
    """
    or_end = sess.open + pd.Timedelta(minutes=or_minutes)
    window = bars[(bars.index > sess.open) & (bars.index <= or_end)]
    flags, fired = [], False
    or_high = float(window["high"].max()) if not window.empty else np.nan
    for t in times:
        if fired or t < or_end or not np.isfinite(or_high):
            flags.append(False)
            continue
        upto = bars.loc[:t]
        hit = bool(not upto.empty and upto["close"].iloc[-1] > or_high)
        flags.append(hit)
        fired = fired or hit
    return flags


def vwap_reclaim_flags(bars: pd.DataFrame, sess: Session, times) -> list[bool]:
    """True when the close is above session VWAP at t but was at/below it at the prior grid t."""
    day = bars[(bars.index > sess.open) & (bars.index <= sess.close)]
    cum_v = day["volume"].cumsum().replace(0, np.nan)
    vwap = (day["close"] * day["volume"]).cumsum() / cum_v
    above = day["close"] > vwap
    flags, prev = [], None
    for t in times:
        s = above.loc[:t]
        now = bool(s.iloc[-1]) if not s.empty else False
        flags.append(prev is False and now)
        prev = now
    return flags


def benchmark_flags(bars: pd.DataFrame, sess: Session, times) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bm_orb5": orb_flags(bars, sess, times, 5),
            "bm_orb15": orb_flags(bars, sess, times, 15),
            "bm_vwap_reclaim": vwap_reclaim_flags(bars, sess, times),
        },
        index=pd.DatetimeIndex(list(times)),
    )


PERTURBABLE = (
    "rvol_star", "gap_star", "rvol_min", "stop_atr_mult", "target_r_mult", "time_limit_min",
    "theta_entry_r", "risk_per_trade",
)


def perturbations(
    params: POCParams,
    *,
    names=PERTURBABLE,
    factors=(0.7, 0.8, 1.2, 1.3),
) -> list[tuple[str, POCParams]]:
    """One variant per (parameter, factor); ints are rounded and kept >= 1."""
    types = {f.name: f.type for f in fields(params)}
    out = []
    for name in names:
        base = getattr(params, name)
        for f in factors:
            val = base * f
            if types[name] in (int, "int"):
                val = max(1, int(round(val)))
            out.append((f"{name}x{f:g}", replace(params, **{name: val})))
    return out
