"""PASS / ESCALATE / STOP decision rule (§4), evaluated mechanically from computed statistics.

Interpretations pre-registered in DECISIONS.md (red-team round 2):
- R2-3: "deflated Sharpe > 0" is read literally as SR > E[max SR] under the logged trial count,
  i.e. DSR probability > 0.5 (the stricter 0.95 is reported alongside, not gated).
- R2-4: in POC v1 (no event features), no-pass + no pre-cost structure + power >= 0.8 => STOP;
  the event-feature round is only entered via ESCALATE.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from intraday.config import PARAMS, POCParams


@dataclass(frozen=True)
class PassInputs:
    # §3 D power (precondition)
    power_pass_025: float  # P(PASS | planted +0.25R)
    power_null: float  # P(PASS | no planted edge)
    n_signal_days: int
    # §4 conditions (primary config, long-only, OOS blocks)
    top_decile_ci_lo: float
    spread_ci_lo: float
    slope_ci_lo: float
    placebo_shuffle_p: float
    placebo_random_p: float
    beats_control_top_decile: bool
    tradesim_ci_lo: float
    tradesim_survives_2x: bool
    frac_years_positive: float
    regimes_ci_lo_positive: int  # of the 3 VIX-tercile regimes
    dsr_prob: float
    pbo: float
    holdout_mean: float
    holdout_vs_oos_p: float  # one-sided p that holdout is below OOS mean
    label_family_same_sign: bool
    # ESCALATE/STOP inputs
    any_precost_monotonic_feature: bool


def conditions(x: PassInputs) -> dict[str, bool]:
    return {
        "top_decile_ci_lo>0": x.top_decile_ci_lo > 0,
        "spread_ci_lo>0": x.spread_ci_lo > 0,
        "slope_ci_lo>0": x.slope_ci_lo > 0,
        "beats_placebo_shuffle": x.placebo_shuffle_p < 0.05,
        "beats_placebo_random": x.placebo_random_p < 0.05,
        "beats_control_top_decile": x.beats_control_top_decile,
        "tradesim_ci_lo>0": x.tradesim_ci_lo > 0,
        "tradesim_survives_2x_costs": x.tradesim_survives_2x,
        "years_positive>=70%": x.frac_years_positive >= 0.70,
        "regimes>=2of3": x.regimes_ci_lo_positive >= 2,
        "dsr>0 (prob>0.5)": x.dsr_prob > 0.5,
        "pbo<0.2": x.pbo < 0.2,
        "holdout_mean>=0": x.holdout_mean >= 0,
        "holdout_not_below_oos": x.holdout_vs_oos_p > 0.05,
        "label_family_same_sign": x.label_family_same_sign,
    }


def evaluate(x: PassInputs, params: POCParams = PARAMS) -> dict:
    """Return {'verdict', 'conditions', 'failed'}; verdict in
    POWER_NOT_MET | INCONCLUSIVE | PASS | ESCALATE | STOP."""
    if x.power_pass_025 < params.power_pass_min or x.power_null > params.power_null_max:
        return {"verdict": "POWER_NOT_MET", "conditions": {}, "failed": ["power"]}
    if x.n_signal_days < params.min_signal_days:
        return {"verdict": "INCONCLUSIVE", "conditions": {}, "failed": ["min_signal_days"]}
    conds = conditions(x)
    failed = [k for k, ok in conds.items() if not ok]
    if not failed:
        verdict = "PASS"
    elif x.power_pass_025 >= 0.80:
        verdict = "ESCALATE" if x.any_precost_monotonic_feature else "STOP"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "conditions": conds, "failed": failed}


def all_passing_inputs(**overrides) -> PassInputs:
    """Convenience for tests/planted runs: a fully passing input set, with overrides."""
    base = dict(
        power_pass_025=0.85, power_null=0.03, n_signal_days=300,
        top_decile_ci_lo=0.05, spread_ci_lo=0.05, slope_ci_lo=0.01,
        placebo_shuffle_p=0.01, placebo_random_p=0.01, beats_control_top_decile=True,
        tradesim_ci_lo=0.001, tradesim_survives_2x=True, frac_years_positive=0.8,
        regimes_ci_lo_positive=2, dsr_prob=0.9, pbo=0.1, holdout_mean=0.001,
        holdout_vs_oos_p=0.3, label_family_same_sign=True, any_precost_monotonic_feature=True,
    )
    base.update(overrides)
    names = {f.name for f in fields(PassInputs)}
    return PassInputs(**{k: v for k, v in base.items() if k in names})
