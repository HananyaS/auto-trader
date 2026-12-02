"""Regime labeling (§109; red-team M2).

The PASS-gate regime is the prior-day VIX tercile ONLY (exactly 3 regimes, each day in one).
IWM-20d-trend is kept as a secondary reported split, not part of the ">= 2 of 3 regimes" gate.
Terciles are fixed ex ante from a reference series (never recomputed per result).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = ("vix_low", "vix_mid", "vix_high")


def vix_tercile_thresholds(reference_prior_vix: pd.Series) -> tuple[float, float]:
    """Pre-registered tercile cut points from a reference period (compute once, store)."""
    q1, q2 = np.quantile(reference_prior_vix.dropna().to_numpy(), [1 / 3, 2 / 3])
    return float(q1), float(q2)


def regime_labels(prior_day_vix: pd.Series, thresholds: tuple[float, float]) -> pd.Series:
    """Map each day's prior-day VIX to exactly one of the 3 regimes."""
    q1, q2 = thresholds
    mid_or_high = np.where(prior_day_vix <= q2, "vix_mid", "vix_high")
    out = np.where(prior_day_vix <= q1, "vix_low", mid_or_high)
    return pd.Series(out, index=prior_day_vix.index)
