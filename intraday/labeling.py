"""Triple-barrier labeling on minute bars (§69-72, §83) + concurrency diagnostics.

Long-only. Barriers are detected on 1-min bar high/low (the bulk data path; the trade tape is
only pulled for the quote sample). Conservative tie-breaks: a bar touching both stop and target
is a STOP (red-team H2), and the same-bar-both rate is reported as a diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabelResult:
    outcome_r: float  # realized R (stop = -1 or worse on gap-through, target = +target_r, ...)
    exit_reason: str  # "stop" | "target" | "time" | "forced"
    exit_time: pd.Timestamp
    same_bar_both: bool  # stop and target both inside the exit bar
    exit_price: float = float("nan")


def triple_barrier(
    minute_bars: pd.DataFrame,
    entry_time: pd.Timestamp,
    entry_price: float,
    stop: float,
    target: float,
    *,
    time_limit_min: int,
    t_exit: pd.Timestamp,
) -> LabelResult:
    """Label one long candidate. ``minute_bars`` indexed by ts with high/low/close columns.

    Monitors bars strictly after ``entry_time`` up to min(entry+time_limit, t_exit).
    """
    if stop >= entry_price:
        raise ValueError("stop must be below entry for a long")
    risk = entry_price - stop
    deadline = min(entry_time + pd.Timedelta(minutes=time_limit_min), t_exit)
    window = minute_bars[(minute_bars.index > entry_time) & (minute_bars.index <= deadline)]

    for ts, bar in window.iterrows():
        hit_stop = bar["low"] <= stop  # first trade <= stop
        hit_target = bar["high"] > target  # must print STRICTLY through the target (§84)
        if hit_stop:
            # gap-through: if the bar opened below the stop, fill at the (worse) open
            bar_open = bar["open"] if "open" in bar.index else stop
            px = min(stop, float(bar_open))
            return LabelResult((px - entry_price) / risk, "stop", ts, bool(hit_target), px)
        if hit_target:
            return LabelResult((target - entry_price) / risk, "target", ts, False, target)

    # No barrier hit: exit at the last bar's close (time limit or forced exit at T_exit).
    if window.empty:
        return LabelResult(0.0, "forced", deadline, False, entry_price)
    last_ts = window.index[-1]
    reason = "forced" if deadline >= t_exit else "time"
    exit_close = float(window.iloc[-1]["close"])
    return LabelResult((exit_close - entry_price) / risk, reason, last_ts, False, exit_close)


def same_bar_both_rate(labels: list[LabelResult]) -> float:
    """Fraction of labels resolved by the same-bar stop&target tie-break (red-team H2)."""
    return float(np.mean([lab.same_bar_both for lab in labels])) if labels else 0.0


def average_uniqueness(trades: pd.DataFrame) -> float:
    """Mean label uniqueness = mean over labels of 1/avg concurrency (red-team M1).

    ``trades`` needs columns: symbol, day, entry_time, exit_time. Concurrency is counted within
    each (symbol, day). 1.0 means no overlap; lower means heavy overlap inflating effective N.
    """
    if trades.empty:
        return 1.0
    uniq: list[float] = []
    for _, grp in trades.groupby(["symbol", "day"]):
        intervals = list(zip(grp["entry_time"], grp["exit_time"], strict=True))
        for a0, a1 in intervals:
            overlaps = sum(1 for b0, b1 in intervals if b0 <= a1 and a0 <= b1)
            uniq.append(1.0 / overlaps)
    return float(np.mean(uniq)) if uniq else 1.0


def triple_barrier_arrays(
    idx: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    low: np.ndarray,
    c: np.ndarray,
    entry_time: np.datetime64,
    entry_price: float,
    stop: float,
    target: float,
    deadline: np.datetime64,
    t_exit: np.datetime64,
) -> LabelResult:
    """Vectorized ``triple_barrier`` on pre-extracted numpy arrays (same rules, same result).

    ``idx`` is the sorted end-stamp array (datetime64). Window = bars stamped in
    (entry_time, deadline]; first bar with low <= stop or high > target decides; a bar with both
    is a stop; stop fills at min(stop, bar open). Used by the pipeline for speed (§ real-scale
    runs label ~10^6 candidates x 9 configs).
    """
    risk = entry_price - stop
    s = int(np.searchsorted(idx, entry_time, side="right"))
    e = int(np.searchsorted(idx, deadline, side="right"))
    if e <= s:
        return LabelResult(0.0, "forced", pd.Timestamp(deadline), False, entry_price)
    lw, hw = low[s:e], h[s:e]
    stop_hits = np.flatnonzero(lw <= stop)
    tgt_hits = np.flatnonzero(hw > target)
    ks = stop_hits[0] if stop_hits.size else None
    kt = tgt_hits[0] if tgt_hits.size else None
    if ks is not None and (kt is None or ks <= kt):
        px = min(stop, float(o[s + ks]))
        return LabelResult((px - entry_price) / risk, "stop", pd.Timestamp(idx[s + ks]),
                           kt is not None and kt == ks, px)
    if kt is not None:
        return LabelResult((target - entry_price) / risk, "target", pd.Timestamp(idx[s + kt]),
                           False, target)
    reason = "forced" if deadline >= t_exit else "time"
    px = float(c[e - 1])
    return LabelResult((px - entry_price) / risk, reason, pd.Timestamp(idx[e - 1]), False, px)
