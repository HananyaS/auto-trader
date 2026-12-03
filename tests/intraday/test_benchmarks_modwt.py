"""§90 causal MODWT energy features, §3 E benchmark flags, §3 F robustness perturbations."""

import numpy as np
import pandas as pd
import pytest

from intraday.benchmarks import benchmark_flags, orb_flags, perturbations, vwap_reclaim_flags
from intraday.config import PARAMS
from intraday.features import FEATURE_REGISTRY, causality_ok, haar_modwt_detail
from intraday.session import candidate_times, session
from intraday.synth import session_bars

T = pd.Timestamp


def _bars(n=200, seed=0):
    rng = np.random.default_rng(seed)
    close = 30 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    idx = pd.date_range("2021-01-04 09:31", periods=n, freq="1min")
    return pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                         "close": close, "volume": 1000.0}, index=idx)


def test_modwt_features_registered_and_causal():
    bars = _bars()
    ts = [bars.index[i] for i in (0, 3, 7, 8, 30, 37, 38, 39, 60, 120, 199)]
    for name in ("modwt_er_l1", "modwt_er_l3"):
        fn = FEATURE_REGISTRY[name][1]
        assert causality_ok(fn, bars, ts), name
        vals = fn(bars).dropna()
        assert len(vals) and vals.between(0, 1).all()


def test_haar_detail_matches_definition():
    x = pd.Series(np.arange(16, dtype=float) ** 2)
    w2 = haar_modwt_detail(x, 2)  # h = 2: (x[t]+x[t-1] - x[t-2]-x[t-3]) / 4
    t = 10
    assert w2.iloc[t] == pytest.approx((x[t] + x[t - 1] - x[t - 2] - x[t - 3]) / 4)
    assert w2.iloc[:3].isna().all()


def test_whole_series_wavelet_energy_leaks():
    """A full-series FFT 'energy ratio' (non-causal) must be caught by the causality test."""
    def fft_ratio(b):
        spec = np.abs(np.fft.rfft(np.log(b["close"]).diff().fillna(0).to_numpy())) ** 2
        hi = spec[len(spec) // 2:].sum() / spec.sum()
        return pd.Series(hi, index=b.index)

    bars = _bars()
    assert not causality_ok(fft_ratio, bars, [bars.index[i] for i in (50, 100, 150)])


def _scripted_session():
    s = session("2021-01-04")
    n = int((s.close - s.open) / pd.Timedelta(minutes=1))
    idx = pd.date_range(s.open + pd.Timedelta(minutes=1), periods=n, freq="1min")
    close = np.full(n, 100.0)
    close[:15] = np.linspace(100, 101, 15)  # opening range 100..101 (15m)
    close[15:40] = 100.5  # inside the range
    close[40:] = 102.0  # breakout after 09:70 -> ~10:10
    df = pd.DataFrame({"open": close, "high": close + 0.05, "low": close - 0.05,
                       "close": close, "volume": 1000.0}, index=idx)
    return s, df


def test_orb_fires_once_on_first_breakout():
    s, bars = _scripted_session()
    times = candidate_times(s, 60)
    f15 = orb_flags(bars, s, times, 15)
    assert sum(f15) == 1
    fired_at = times[f15.index(True)]
    assert fired_at >= s.open + pd.Timedelta(minutes=15)
    assert bars.loc[:fired_at, "close"].iloc[-1] > 101.05  # above the 15m OR high
    # no flag before the opening range completes
    assert not any(f for t, f in zip(times, f15, strict=True) if t < T("2021-01-04 09:45"))


def test_vwap_reclaim_requires_cross_from_below():
    s = session("2021-01-04")
    bars = session_bars(s, seed=11, vol_per_min=0.003)
    times = candidate_times(s, 60)
    flags = vwap_reclaim_flags(bars, s, times)
    assert not flags[0]  # needs a prior grid point to be "from below"
    day = bars[(bars.index > s.open)]
    vwap = (day["close"] * day["volume"]).cumsum() / day["volume"].cumsum()
    above = day["close"] > vwap
    for i, (t, f) in enumerate(zip(times, flags, strict=True)):
        if f:
            assert above.loc[:t].iloc[-1] and not above.loc[:times[i - 1]].iloc[-1]


def test_pipeline_carries_benchmark_flags():
    from intraday.pipeline import label_name_day

    s = session("2021-01-04")
    df = label_name_day(session_bars(s, seed=7), s, "SYN", 0.8)
    for col in ("bm_orb5", "bm_orb15", "bm_vwap_reclaim"):
        assert col in df.columns and df[col].dtype == bool
    assert df["bm_orb5"].sum() <= 1 and df["bm_orb15"].sum() <= 1
    flags = benchmark_flags(session_bars(s, seed=7), s, candidate_times(s, 60))
    assert list(flags["bm_orb5"]) == list(df["bm_orb5"])


def test_perturbations_cover_pm_20_30():
    variants = perturbations(PARAMS)
    labels = [lab for lab, _ in variants]
    assert len(variants) == 8 * 4
    assert "rvol_starx0.7" in labels and "stop_atr_multx1.3" in labels
    d = dict(variants)
    assert d["rvol_starx1.2"].rvol_star == pytest.approx(6.0)
    assert d["time_limit_minx0.8"].time_limit_min == 48  # int rounded
    assert PARAMS.rvol_star == 5.0  # original frozen params untouched
