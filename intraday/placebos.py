"""Placebos (§3 C): the edge must beat both of these nulls.

(i) labels shuffled within day x time-of-day bucket — destroys the signal, keeps the marginal
    label distribution per bucket.
(ii) random-entry outcomes on the same name-days — destroys entry-timing selection, keeps the
    day/market effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def shuffle_labels_within_bucket(
    trades: pd.DataFrame,
    *,
    bucket_cols=("day", "tod_bucket"),
    value_col: str = "r",
    seed: int = 0,
) -> pd.DataFrame:
    out = trades.copy()
    rng = np.random.default_rng(seed)
    for _, idx in out.groupby(list(bucket_cols)).groups.items():
        vals = out.loc[idx, value_col].to_numpy()
        out.loc[idx, value_col] = rng.permutation(vals)
    return out


def random_entry_outcomes(
    trades: pd.DataFrame, *, day_col: str = "day", value_col: str = "r", seed: int = 0
) -> pd.DataFrame:
    """Reassign each trade a random outcome drawn (with replacement) from the same day's pool."""
    out = trades.copy()
    rng = np.random.default_rng(seed)
    for _, idx in out.groupby(day_col).groups.items():
        pool = out.loc[idx, value_col].to_numpy()
        out.loc[idx, value_col] = rng.choice(pool, size=len(idx), replace=True)
    return out
