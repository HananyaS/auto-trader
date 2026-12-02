"""Day-clustered bootstrap, H3 (DSR honest trial count), M5 (PBO via CSCV)."""

import numpy as np
import pandas as pd

from intraday.stats import (
    _norm_cdf,
    _norm_ppf,
    day_block_bootstrap_ci,
    deflated_sharpe,
    expected_max_sharpe,
    pbo_cscv,
)


def test_norm_helpers_roundtrip():
    for p in (0.01, 0.2, 0.5, 0.8, 0.99):
        assert abs(_norm_cdf(_norm_ppf(p)) - p) < 1e-6


def test_day_block_bootstrap_ci():
    rng = np.random.default_rng(0)
    pos = pd.DataFrame(
        {"day": np.repeat(np.arange(60), 5), "r": rng.normal(0.4, 1.0, 300)}
    )
    lo, hi = day_block_bootstrap_ci(pos, n=500)
    assert lo > 0 and hi > lo
    zero = pos.assign(r=rng.normal(0.0, 1.0, 300))
    lo0, hi0 = day_block_bootstrap_ci(zero, n=500)
    assert lo0 < 0 < hi0


def test_bootstrap_is_day_clustered():
    """A single huge day must move the CI as one unit (days, not trades, are resampled)."""
    df = pd.DataFrame({"day": [0] * 50 + list(range(1, 11)), "r": [5.0] * 50 + [0.0] * 10})
    lo, hi = day_block_bootstrap_ci(df, n=1000, seed=1)
    # with day-resampling the mean is often 0 (big day not drawn) -> wide CI touching ~0
    assert lo < 1.0 < hi


def test_deflated_sharpe_counts_trials():
    """H3: more trials -> higher benchmark -> lower DSR (honest count matters)."""
    dsr = [deflated_sharpe(0.15, sharpe_std=0.05, n_trials=n, n_obs=500) for n in (1, 9, 50, 200)]
    assert all(a > b for a, b in zip(dsr, dsr[1:], strict=False))
    assert expected_max_sharpe(1, 0.05) == 0.0
    assert expected_max_sharpe(100, 0.05) > expected_max_sharpe(10, 0.05)


def test_pbo_detects_overfit():
    """M5: noise configs -> PBO ~ 0.5; one genuinely dominant config -> PBO ~ 0."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, (64, 12))
    genuine = noise.copy()
    genuine[:, 0] += 1.5
    p_noise = pbo_cscv(noise, n_partitions=8)
    p_gen = pbo_cscv(genuine, n_partitions=8)
    assert p_gen < 0.2
    assert p_noise > p_gen
