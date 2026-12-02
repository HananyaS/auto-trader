"""Day-clustered statistics: bootstrap CIs, deflated Sharpe, PBO/CSCV (§3 A-D, §4; red-team H3, M5).

Dependency-light (numpy + stdlib math only; no scipy) so it runs anywhere the suite runs.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

_GAMMA = 0.5772156649015329  # Euler-Mascheroni


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    def poly(coefs, x):  # Horner evaluation
        acc = 0.0
        for k in coefs:
            acc = acc * x + k
        return acc

    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return poly(c, q) / (poly(d, q) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -poly(c, q) / (poly(d, q) * q + 1)
    q = p - 0.5
    r = q * q
    return poly(a, r) * q / (poly(b, r) * r + 1)


def day_block_bootstrap_ci(
    trades: pd.DataFrame,
    *,
    value_col: str = "r",
    day_col: str = "day",
    n: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI for the mean, resampling whole DAYS (clustered) with replacement."""
    if trades.empty:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    by_day = [g[value_col].to_numpy() for _, g in trades.groupby(day_col)]
    days = np.arange(len(by_day))
    means = np.empty(n)
    for i in range(n):
        pick = rng.choice(days, size=len(days), replace=True)
        vals = np.concatenate([by_day[j] for j in pick])
        means[i] = vals.mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def expected_max_sharpe(n_trials: int, sharpe_std: float) -> float:
    """Expected maximum of n_trials Sharpe ratios drawn with cross-trial std (the DSR benchmark)."""
    if n_trials < 1:
        raise ValueError("n_trials >= 1")
    if n_trials == 1:
        return 0.0
    return sharpe_std * (
        (1 - _GAMMA) * _norm_ppf(1 - 1.0 / n_trials)
        + _GAMMA * _norm_ppf(1 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe(
    observed_sharpe: float,
    *,
    sharpe_std: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Deflated Sharpe probability. Decreasing in ``n_trials`` (red-team H3: honest count)."""
    sr0 = expected_max_sharpe(n_trials, sharpe_std)
    var_term = 1 - skew * observed_sharpe + ((kurtosis - 1) / 4) * observed_sharpe**2
    denom = math.sqrt(max(1e-12, var_term))
    return _norm_cdf((observed_sharpe - sr0) * math.sqrt(max(1, n_obs - 1)) / denom)


def pbo_cscv(perf_matrix: np.ndarray, n_partitions: int = 16) -> float:
    """Probability of Backtest Overfitting via CSCV (Bailey et al.).

    ``perf_matrix`` is (T observations x N configs) of per-period performance. Returns the
    fraction of IS/OOS splits where the best in-sample config lands below the OOS median.
    """
    perf = np.asarray(perf_matrix, dtype=float)
    _t, n_cfg = perf.shape
    if n_cfg < 2:
        return 0.0
    s = min(n_partitions, perf.shape[0])
    s -= s % 2  # even
    parts = np.array_split(np.arange(perf.shape[0]), s)
    logits = []
    for is_idx in itertools.combinations(range(s), s // 2):
        is_rows = np.concatenate([parts[i] for i in is_idx])
        oos_rows = np.concatenate([parts[i] for i in range(s) if i not in is_idx])
        best = int(np.argmax(perf[is_rows].mean(axis=0)))
        oos_mean = perf[oos_rows].mean(axis=0)
        # relative rank of the IS-best config out-of-sample, in (0,1)
        rank = (np.sum(oos_mean <= oos_mean[best])) / (n_cfg + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))
