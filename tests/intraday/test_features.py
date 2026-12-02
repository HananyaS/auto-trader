"""H4: every registered feature is causal; L1: POC v1 registry excludes event/LLM/boomscan."""

import numpy as np
import pandas as pd

from intraday.config import PARAMS
from intraday.features import FEATURE_REGISTRY, causality_ok


def _session(n=120, seed=1):
    rng = np.random.default_rng(seed)
    close = 20 + np.cumsum(rng.normal(0, 0.05, n))
    idx = pd.date_range("2021-01-04 09:30", periods=n, freq="1min")
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.03,
            "low": close - 0.03,
            "close": close,
            "volume": rng.integers(1_000, 10_000, n).astype(float),
        },
        index=idx,
    )


def _sample_ts(bars):
    # include early-session boundaries where lookbacks are unavailable (NaN) + spread over day
    picks = [0, 1, 3, 4, 5, 6, 14, 15, 16, 30, 59, 60, 90, len(bars) - 1]
    return [bars.index[i] for i in picks]


def test_all_features_causal():
    bars = _session()
    ts = _sample_ts(bars)
    for name, (_family, fn) in FEATURE_REGISTRY.items():
        assert causality_ok(fn, bars, ts), f"feature {name} is not causal"


def test_causality_test_catches_leak():
    bars = _session()
    centered = lambda b: b["close"].rolling(9, center=True).mean()  # noqa: E731  (non-causal)
    full_norm = lambda b: (b["close"] - b["close"].mean()) / b["close"].std()  # noqa: E731
    assert not causality_ok(centered, bars, _sample_ts(bars))
    assert not causality_ok(full_norm, bars, _sample_ts(bars))


def test_missing_lookback_is_nan_not_filled():
    bars = _session()
    r15 = FEATURE_REGISTRY["ret_15"][1](bars)
    assert r15.iloc[:15].isna().all()  # never back-filled from a prior session
    orh = FEATURE_REGISTRY["or_high_distance"][1](bars)
    assert orh.iloc[: PARAMS.opening_range_min - 1].isna().all()


def test_poc_v1_feature_registry():
    families = {fam for fam, _ in FEATURE_REGISTRY.values()}
    assert families.isdisjoint(PARAMS.forbidden_feature_families)
    assert not any(
        bad in name for name in FEATURE_REGISTRY for bad in PARAMS.forbidden_feature_families
    )
