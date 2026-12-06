"""Model-free sorts and monotonicity statistics with day-clustered CIs (§3 A, §4).

Bins are assigned ONCE on the evaluated sample (fixed labels), then whole days are resampled to get
CIs for: top-decile mean R, top-minus-bottom spread, and the slope of decile means vs bin index.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def assign_bins(df: pd.DataFrame, score_col: str, n_bins: int = 10) -> pd.Series:
    ranks = df[score_col].rank(method="first")
    return pd.qcut(ranks, n_bins, labels=False)


def decile_means(df: pd.DataFrame, bins: pd.Series, r_col: str = "r") -> pd.Series:
    return df[r_col].groupby(bins).mean()


def _slope(means: pd.Series) -> float:
    m = means.dropna()
    if len(m) < 2:
        return float("nan")
    x = m.index.to_numpy(dtype=float)
    return float(np.polyfit(x, m.to_numpy(), 1)[0])


def day_bootstrap(
    df: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    *,
    day_col: str = "day",
    n: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Distribution of ``stat_fn`` over day-block resamples (days drawn with replacement)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(day_col)]
    out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(groups), size=len(groups))
        out[i] = stat_fn(pd.concat([groups[j] for j in pick], ignore_index=True))
    return out


def ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if s.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(s, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _bootstrap_bin_means(
    df: pd.DataFrame, bins: pd.Series, r_col: str, day_col: str, n_bins: int, n: int, seed: int
) -> np.ndarray:
    """(n x n_bins) bin means over day-block resamples — vectorized via day multiplicities."""
    day_codes, _ = pd.factorize(df[day_col])
    n_days = int(day_codes.max()) + 1
    b = bins.to_numpy(dtype=int)
    r = df[r_col].to_numpy(dtype=float)
    sums = np.zeros((n_days, n_bins))
    cnts = np.zeros((n_days, n_bins))
    np.add.at(sums, (day_codes, b), r)
    np.add.at(cnts, (day_codes, b), 1.0)
    rng = np.random.default_rng(seed)
    out = np.empty((n, n_bins))
    chunk = 250
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        picks = rng.integers(0, n_days, size=(m, n_days))
        w = np.zeros((m, n_days))
        np.add.at(w, (np.repeat(np.arange(m), n_days), picks.ravel()), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s : s + m] = (w @ sums) / (w @ cnts)
    return out


def _row_slopes(means: np.ndarray) -> np.ndarray:
    x = np.arange(means.shape[1], dtype=float)
    w = np.isfinite(means)
    y = np.where(w, means, 0.0)
    cnt = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = (w * x).sum(1) / cnt
        ym = y.sum(1) / cnt
        dx = np.where(w, x - xm[:, None], 0.0)
        cov = (dx * np.where(w, y - ym[:, None], 0.0)).sum(1)
        var = (dx**2).sum(1)
        return cov / var


def sort_report(
    df: pd.DataFrame,
    score_col: str,
    *,
    r_col: str = "r",
    day_col: str = "day",
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Top-decile, top-minus-bottom, and slope CIs for one score (feature or model output).

    ``alpha`` is the two-sided CI level; pass a Bonferroni-adjusted value when scanning many
    features (red-team R2-14).
    """
    d = df.reset_index(drop=True)
    bins = assign_bins(d, score_col, n_bins)
    boot = _bootstrap_bin_means(d, bins, r_col, day_col, n_bins, n_boot, seed)
    return {
        "decile_means": decile_means(d, bins, r_col),
        "top_ci": ci(boot[:, -1], alpha),
        "spread_ci": ci(boot[:, -1] - boot[:, 0], alpha),
        "slope_ci": ci(_row_slopes(boot), alpha),
    }


def effective_n(df: pd.DataFrame, r_col: str = "r", day_col: str = "day") -> dict:
    """Design effect 1 + (m-1)*rho with rho the intraclass correlation within days."""
    groups = df.groupby(day_col)[r_col]
    m = float(groups.size().mean())
    total_var = float(df[r_col].var(ddof=1))
    between = float(groups.mean().var(ddof=1))
    rho = 0.0 if total_var <= 0 or m <= 1 else max(0.0, (between - total_var / m) / total_var)
    deff = 1 + (m - 1) * rho
    return {"n": len(df), "days": groups.ngroups, "m": m, "rho": rho, "deff": deff,
            "n_eff": len(df) / deff}
