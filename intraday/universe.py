"""Universe / in-play detection (§2, §56-58; red-team M3).

RVOL5 = first-5-min volume / mean first-5-min volume over the prior ``window`` sessions.
A symbol with fewer than ``min_prior_sessions`` of history has an undefined baseline and is
EXCLUDED (deterministic, pre-registered) to avoid IPO selection bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday.config import PARAMS, POCParams


def rvol5(first5_vol: pd.Series, window: int = PARAMS.rvol_window) -> pd.Series:
    """Per-day RVOL5; NaN until ``window`` prior sessions exist (baseline undefined)."""
    baseline = first5_vol.rolling(window).mean().shift(1)
    return first5_vol / baseline


def is_in_play(rvol5_value: float, gap: float, params: POCParams = PARAMS) -> bool:
    """In-play if RVOL5 >= R*, or (|gap| >= G* and RVOL5 >= R_min). NaN RVOL5 -> excluded."""
    if not np.isfinite(rvol5_value):
        return False  # < min_prior_sessions of history (red-team M3)
    if rvol5_value >= params.rvol_star:
        return True
    return abs(gap) >= params.gap_star and rvol5_value >= params.rvol_min


def select_in_play(day_table: pd.DataFrame, params: POCParams = PARAMS) -> pd.DataFrame:
    """Filter one day's candidates. ``day_table`` columns: symbol, prior_close, rvol5, gap.

    Applies price>=min_price, the in-play rule, then keeps the top N_max by RVOL5.
    """
    df = day_table.copy()
    df = df[df["prior_close"] >= params.min_price]
    rv = df["rvol5"].to_numpy(dtype=float)
    gap = df["gap"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):  # vectorized is_in_play (NaN RVOL5 -> excluded)
        keep = np.isfinite(rv) & (
            (rv >= params.rvol_star) | ((np.abs(gap) >= params.gap_star) & (rv >= params.rvol_min))
        )
    df = df[keep]
    return df.sort_values("rvol5", ascending=False).head(params.n_max_names)
