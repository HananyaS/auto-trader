"""§3 D power harness: runs the full chain on a tiny synthetic book; null must not PASS."""

from intraday.power_harness import HarnessConfig, run_once

TINY = HarnessConfig(n_days_research=150, n_days_holdout=40, per_day=12, n_boot=60, n_perm=20)
EXPECTED = {
    "top_decile_ci_lo>0", "spread_ci_lo>0", "slope_ci_lo>0", "beats_placebo_shuffle",
    "beats_placebo_random", "beats_control_top_decile", "tradesim_ci_lo>0",
    "tradesim_survives_2x_costs", "years_positive>=70%", "regimes>=2of3", "dsr>0 (prob>0.5)",
    "pbo<0.2", "holdout_mean>=0", "holdout_not_below_oos", "label_family_same_sign",
    "min_signal_days",
}


def test_run_once_reports_every_condition():
    res = run_once(0.0, seed=1, cfg=TINY)
    assert EXPECTED <= set(res)
    assert res["passed"] == all(res[k] for k in EXPECTED)


def test_null_does_not_pass():
    assert not run_once(0.0, seed=2, cfg=TINY)["passed"]


def test_planted_edge_improves_conditions():
    null = run_once(0.0, seed=3, cfg=TINY)
    strong = run_once(0.6, seed=3, cfg=TINY)
    met = lambda r: sum(bool(r[k]) for k in EXPECTED)  # noqa: E731
    assert met(strong) > met(null)
    assert strong["mean_daily_ret"] > null["mean_daily_ret"]
