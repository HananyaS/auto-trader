"""§3 A model-free sorts + §4 monotonicity CIs, day-clustered; small power sanity run."""

import numpy as np
import pandas as pd

from intraday.sorts import ci, day_bootstrap, effective_n, sort_report
from intraday.synth import candidate_book


def test_monotone_signal_detected():
    rng = np.random.default_rng(0)
    n_days, per = 120, 20
    df = pd.DataFrame(
        {"day": np.repeat(np.arange(n_days), per), "score": rng.normal(0, 1, n_days * per)}
    )
    df["r"] = 0.3 * df["score"] + rng.normal(0, 1, len(df))
    rep = sort_report(df, "score", n_boot=400)
    assert rep["top_ci"][0] > 0 and rep["spread_ci"][0] > 0 and rep["slope_ci"][0] > 0
    assert rep["decile_means"].is_monotonic_increasing or rep["decile_means"].iloc[-1] > 0


def test_null_spread_ci_straddles_zero():
    df = candidate_book(n_days=120, per_day=20, edge_r=0.0, seed=1)
    rep = sort_report(df, "score", n_boot=400)
    lo, hi = rep["spread_ci"]
    assert lo < 0 < hi


def test_fast_bootstrap_matches_generic():
    df = candidate_book(n_days=60, per_day=10, edge_r=0.4, seed=2)
    fast = sort_report(df, "score", n_boot=1500, seed=3)["top_ci"]
    d = df.copy()
    d["_bin"] = pd.qcut(d["score"].rank(method="first"), 10, labels=False)
    slow = ci(day_bootstrap(d, lambda x: x.loc[x["_bin"] == 9, "r"].mean(), n=1500, seed=4))
    assert abs(fast[0] - slow[0]) < 0.12 and abs(fast[1] - slow[1]) < 0.12


def test_sort_power_sanity():
    """Planted +0.40R on the top decile is detected far more often than the null fires."""
    hits_planted = hits_null = 0
    reps = 20
    for s in range(reps):
        p = sort_report(candidate_book(150, 20, edge_r=0.40, seed=100 + s), "score", n_boot=300)
        z = sort_report(candidate_book(150, 20, edge_r=0.0, seed=500 + s), "score", n_boot=300)
        hits_planted += p["spread_ci"][0] > 0
        hits_null += z["spread_ci"][0] > 0
    assert hits_planted / reps >= 0.8
    assert hits_null / reps <= 0.2


def test_effective_n_design_effect():
    rng = np.random.default_rng(5)
    day_shock = np.repeat(rng.normal(0, 1, 50), 20)
    df = pd.DataFrame(
        {"day": np.repeat(np.arange(50), 20), "r": day_shock + rng.normal(0, 0.5, 1000)}
    )
    rep = effective_n(df)
    assert rep["deff"] > 5 and rep["n_eff"] < 200  # strong within-day correlation shrinks N
    iid = df.assign(r=rng.normal(0, 1, 1000))
    assert effective_n(iid)["deff"] < 1.5
