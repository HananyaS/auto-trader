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
    """Permute ``value_col`` within each bucket (vectorized: grouped lexsort)."""
    out = trades.copy()
    rng = np.random.default_rng(seed)
    codes = out.groupby(list(bucket_cols), sort=False).ngroup().to_numpy()
    vals = out[value_col].to_numpy()
    grouped_pos = np.argsort(codes, kind="stable")
    shuffled_pos = np.lexsort((rng.random(len(codes)), codes))
    new = np.empty_like(vals)
    new[grouped_pos] = vals[shuffled_pos]
    out[value_col] = new
    return out


def permutation_p(
    stat_fn,
    df: pd.DataFrame,
    permute_fn,
    *,
    n: int = 1000,
    seed: int = 0,
) -> float:
    """One-sided p that the observed statistic is reached under the placebo (§142).

    ``permute_fn(df, seed=...)`` must permute WITHIN days (day-block), e.g.
    ``shuffle_labels_within_bucket`` or ``random_entry_outcomes``. p = (1 + #{perm >= obs}) / (n+1).
    """
    observed = stat_fn(df)
    hits = sum(stat_fn(permute_fn(df, seed=seed + i)) >= observed for i in range(n))
    return (1 + hits) / (n + 1)


def random_entry_outcomes(
    trades: pd.DataFrame, *, day_col: str = "day", value_col: str = "r", seed: int = 0
) -> pd.DataFrame:
    """Reassign each trade a random outcome drawn (with replacement) from the same day's pool."""
    out = trades.copy()
    rng = np.random.default_rng(seed)
    codes, _ = pd.factorize(out[day_col])
    vals = out[value_col].to_numpy()
    grouped_pos = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.cumsum(counts) - counts
    offsets = (rng.random(len(codes)) * counts[codes]).astype(int)
    out[value_col] = vals[grouped_pos[starts[codes] + offsets]]
    return out
