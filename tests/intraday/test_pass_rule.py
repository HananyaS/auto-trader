"""§4 decision rule: PASS / ESCALATE / STOP / INCONCLUSIVE / POWER_NOT_MET."""

from intraday.pass_rule import all_passing_inputs, evaluate


def test_all_conditions_pass():
    assert evaluate(all_passing_inputs())["verdict"] == "PASS"


def test_power_precondition_blocks_reading_results():
    assert evaluate(all_passing_inputs(power_pass_025=0.65))["verdict"] == "POWER_NOT_MET"
    assert evaluate(all_passing_inputs(power_null=0.08))["verdict"] == "POWER_NOT_MET"


def test_min_signal_days_inconclusive():
    assert evaluate(all_passing_inputs(n_signal_days=120))["verdict"] == "INCONCLUSIVE"


def test_escalate_vs_stop_vs_inconclusive():
    fail = dict(tradesim_ci_lo=-0.001)
    assert evaluate(all_passing_inputs(**fail))["verdict"] == "ESCALATE"
    assert (
        evaluate(all_passing_inputs(**fail, any_precost_monotonic_feature=False))["verdict"]
        == "STOP"
    )
    # readable (>=70%) but under-powered for a negative verdict (<80%) -> inconclusive
    assert evaluate(all_passing_inputs(**fail, power_pass_025=0.75))["verdict"] == "INCONCLUSIVE"


def test_each_condition_can_fail():
    cases = {
        "top_decile_ci_lo>0": dict(top_decile_ci_lo=-0.01),
        "slope_ci_lo>0": dict(slope_ci_lo=0.0),
        "beats_placebo_shuffle": dict(placebo_shuffle_p=0.2),
        "tradesim_survives_2x_costs": dict(tradesim_survives_2x=False),
        "years_positive>=70%": dict(frac_years_positive=0.6),
        "regimes>=2of3": dict(regimes_ci_lo_positive=1),
        "dsr>0 (prob>0.5)": dict(dsr_prob=0.45),
        "pbo<0.2": dict(pbo=0.25),
        "holdout_not_below_oos": dict(holdout_vs_oos_p=0.01),
        "label_family_same_sign": dict(label_family_same_sign=False),
    }
    for name, override in cases.items():
        res = evaluate(all_passing_inputs(**override))
        assert res["verdict"] != "PASS" and name in res["failed"], name
