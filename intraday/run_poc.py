"""End-to-end POC run (spec §2-§4) over any ``DataSource``.

Pipeline: sessions -> sealed holdout split -> per-day in-play selection (+ 20% control sample)
-> labels for the 9-config family -> walk-forward GBM on the primary config -> decile sorts,
model-free feature sorts, placebos, control, benchmarks -> PDT trade sim (+2x costs) -> years,
regimes, DSR (ledger trial count), PBO over the 9 configs, label-family sign check -> holdout
(opened once) -> optional bar-vs-quote fill validation -> §4 verdict. Every OOS look is logged.

A real run needs an Alpaca-backed ``DataSource`` (built in a session with data access); the
synthetic source in ``synth.SyntheticMarket`` exercises the identical code path.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from intraday.config import PARAMS, POCParams
from intraday.features import FEATURE_REGISTRY
from intraday.gbm import GRID, train_predictor, walk_forward_gbm
from intraday.pass_rule import PassInputs, conditions, evaluate
from intraday.pipeline import (
    CONFIG_FAMILY,
    PRIMARY_CONFIG,
    config_name,
    default_spread_frac,
    label_name_day,
)
from intraday.placebos import permutation_p, random_entry_outcomes, shuffle_labels_within_bucket
from intraday.quotepath import compare_fill_paths, quote_path_fill
from intraday.regime import regime_labels, vix_tercile_thresholds
from intraday.session import session
from intraday.sorts import effective_n, sort_report
from intraday.stats import day_block_bootstrap_ci, deflated_sharpe, pbo_cscv
from intraday.tradesim import simulate
from intraday.trial_log import dsr_trial_count, log_trial
from intraday.universe import select_in_play
from intraday.walkforward import split_holdout

CONTEXT_FEATURES = ["gap", "quoted_spread", "rvol_tod", "rvol5"]
MODEL_FEATURES = list(FEATURE_REGISTRY) + CONTEXT_FEATURES


class DataSource(Protocol):
    def sessions(self) -> list[pd.Timestamp]: ...
    def day_table(self, day: pd.Timestamp) -> pd.DataFrame: ...  # symbol,prior_close,rvol5,gap,adv
    def minute_bars(self, symbol: str, day: pd.Timestamp) -> pd.DataFrame: ...
    def prior_daily_atr14(self, symbol: str, day: pd.Timestamp) -> float: ...
    def vol_profile(self, symbol: str, day: pd.Timestamp) -> pd.Series | None: ...
    def prior_vix(self, day: pd.Timestamp) -> float: ...
    def quotes(self, symbol: str, day: pd.Timestamp, start=None, end=None) -> pd.DataFrame | None:
        ...
    # optional: ``prefetch(day, symbols)`` batches the day's full-day bar pulls


@dataclass
class RunConfig:
    out_dir: Path
    holdout_days: int = 252
    grid: list = field(default_factory=lambda: GRID)
    n_boot: int = PARAMS.n_bootstrap
    n_perm: int = PARAMS.n_permutations
    control_frac: float = 0.2
    min_control_adv: float = 1e6
    power_pass_025: float = 0.05  # from the latest §3 D pre-check (docs/results)
    power_null: float = 0.0
    fill_check_trades: int = 300
    seed: int = 0
    run_id: str = "run"
    save_oos: bool = False
    spread_fn: object = default_spread_frac
    params: POCParams = PARAMS


# --- sealed holdout ------------------------------------------------------------------


class HoldoutSeal:
    """Pins the holdout day list by hash and allows exactly one opening (§113)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _digest(days) -> str:
        return hashlib.sha256(",".join(str(pd.Timestamp(d).date()) for d in days).encode()) \
            .hexdigest()

    def seal(self, days) -> dict:
        if self.path.exists():
            rec = json.loads(self.path.read_text())
            if rec["digest"] != self._digest(days):
                raise RuntimeError("holdout day list changed since sealing")
            return rec
        rec = {"digest": self._digest(days), "n_days": len(days),
               "first": str(pd.Timestamp(days[0]).date()) if days else None,
               "last": str(pd.Timestamp(days[-1]).date()) if days else None, "opened": []}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rec, indent=2))
        return rec

    def open(self, days) -> None:
        rec = self.seal(days)
        if rec["opened"]:
            raise RuntimeError(f"holdout already opened at {rec['opened'][0]} (open once, §113)")
        rec["opened"].append(pd.Timestamp.now("UTC").isoformat(timespec="seconds"))
        self.path.write_text(json.dumps(rec, indent=2))


# --- candidate construction -------------------------------------------------------


def build_candidates(
    ds: DataSource, days, cfg: RunConfig, *, configs=None, with_control: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(in-play candidates for ``configs`` (default: the 9-config family), control-sample
    candidates for the primary config)."""
    configs = configs or CONFIG_FAMILY
    rng = np.random.default_rng(cfg.seed)
    frames, controls = [], []
    for day in days:
        sess = session(day)
        table = ds.day_table(day)
        inplay = select_in_play(table, cfg.params)
        pick = pd.DataFrame(columns=table.columns)
        if with_control:
            rest = table[~table["symbol"].isin(inplay["symbol"])]
            rest = rest[(rest["prior_close"] >= cfg.params.min_price)
                        & (rest["adv"] >= cfg.min_control_adv)]
            pick = rest[rng.random(len(rest)) < cfg.control_frac]
        if hasattr(ds, "prefetch"):
            ds.prefetch(day, [*inplay["symbol"], *pick["symbol"]])
        for r in inplay.itertuples():
            df = label_name_day(
                ds.minute_bars(r.symbol, day), sess, r.symbol,
                ds.prior_daily_atr14(r.symbol, day), rvol5=r.rvol5, prior_close=r.prior_close,
                vol_profile=ds.vol_profile(r.symbol, day), configs=configs,
                spread_frac_fn=cfg.spread_fn,
            )
            if not df.empty:
                frames.append(df)
        for r in pick.itertuples():
            df = label_name_day(
                ds.minute_bars(r.symbol, day), sess, r.symbol,
                ds.prior_daily_atr14(r.symbol, day), rvol5=r.rvol5, prior_close=r.prior_close,
                vol_profile=ds.vol_profile(r.symbol, day), spread_frac_fn=cfg.spread_fn,
            )
            if not df.empty:
                controls.append(df)
    cands = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ctrl = pd.concat(controls, ignore_index=True) if controls else pd.DataFrame()
    return cands, ctrl


# --- helpers ------------------------------------------------------------------------


def _sim_daily(trades: pd.DataFrame, days, params: POCParams) -> tuple[pd.Series, object]:
    t = trades.rename(columns={"volume_5m": "volume"})
    if t.empty:
        return pd.Series(0.0, index=sorted(set(days))), None
    sim = simulate(t, params)
    return sim.daily_returns.reindex(sorted(set(days)), fill_value=0.0), sim


def _top(df: pd.DataFrame, score: str = "pred_edge_r") -> pd.DataFrame:
    return df[df[score] >= df[score].quantile(0.9)]


def _ci_lo(daily: pd.Series, n: int, seed: int) -> float:
    return day_block_bootstrap_ci(
        pd.DataFrame({"day": daily.index, "r": daily.to_numpy()}), n=n, seed=seed
    )[0]


def run(ds: DataSource, cfg: RunConfig) -> dict:
    p = cfg.params
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "trials.jsonl"
    rid = cfg.run_id

    def trial(tid, family, desc, conf):
        log_trial(f"{rid}:{tid}", family, description=desc, config=conf, dataset="oos",
                  result_ref=str(out / "report.json"), path=ledger)

    research_days, holdout_days = split_holdout(ds.sessions(), holdout_days=cfg.holdout_days)
    seal = HoldoutSeal(out / "holdout_seal.json")
    if seal.seal(holdout_days)["opened"]:  # fail fast: a sealed holdout is opened once (§113)
        raise RuntimeError("holdout already opened for this run directory; start a new run_id")

    cands, control = build_candidates(ds, research_days, cfg)
    if cands.empty:
        raise RuntimeError("no in-play candidates in the research span")
    primary = cands[cands["config"] == config_name(*PRIMARY_CONFIG)].reset_index(drop=True)

    oos, folds = walk_forward_gbm(primary, MODEL_FEATURES, grid=cfg.grid, seed=cfg.seed)
    trial("gbm", "gbm_walkforward", "meta-label GBM, primary config", {"grid": len(cfg.grid)})
    rep = sort_report(oos, "pred_edge_r", n_boot=cfg.n_boot, seed=cfg.seed)

    # Model-free pre-cost sorts (ESCALATE input): mid-to-mid R, Bonferroni across features, and
    # "monotonic" = top-minus-bottom AND slope CIs exclude 0 with the same sign (R2-14).
    tested = [f for f in MODEL_FEATURES if oos[f].notna().sum() >= 50]
    alpha_f = 0.05 / max(1, len(tested))
    feat_sorts, any_precost = {}, False
    for f in tested:
        pre = sort_report(oos.dropna(subset=[f]), f, r_col="r_precost", n_boot=cfg.n_boot,
                          seed=cfg.seed, alpha=alpha_f)
        (s_lo, s_hi), (k_lo, k_hi) = pre["spread_ci"], pre["slope_ci"]
        mono = bool((s_lo > 0 and k_lo > 0) or (s_hi < 0 and k_hi < 0))
        any_precost |= mono
        feat_sorts[f] = {"precost_spread_ci": [s_lo, s_hi], "precost_slope_ci": [k_lo, k_hi],
                         "monotonic": mono}
        trial(f"sort:{f}", "model_free_sorts", f"decile sort {f} (pre-cost)", {"feature": f})

    def top_mean(df):
        return _top(df)["r"].mean()

    p_shuffle = permutation_p(top_mean, oos, shuffle_labels_within_bucket, n=cfg.n_perm,
                              seed=cfg.seed)
    p_random = permutation_p(top_mean, oos, random_entry_outcomes, n=cfg.n_perm, seed=cfg.seed)

    # Cost-sorting diagnostic (R2-14): the model's score subtracts ex-ante cost, so net-R spread,
    # slope and net-R placebos can "pass" on a null market just by ranking cheap trades first.
    # The same tests on mid-to-mid R show whether any ranking skill is left beyond cost.
    pre_rep = sort_report(oos, "pred_edge_r", r_col="r_precost", n_boot=cfg.n_boot, seed=cfg.seed)

    def top_mean_pre(df):
        return _top(df)["r_precost"].mean()

    p_shuffle_pre = permutation_p(
        top_mean_pre, oos,
        lambda d, seed: shuffle_labels_within_bucket(d, value_col="r_precost", seed=seed),
        n=cfg.n_perm, seed=cfg.seed)
    cost_diag = {"precost_top_ci": list(pre_rep["top_ci"]),
                 "precost_spread_ci": list(pre_rep["spread_ci"]),
                 "precost_slope_ci": list(pre_rep["slope_ci"]),
                 "precost_placebo_shuffle_p": float(p_shuffle_pre)}

    final = train_predictor(primary, MODEL_FEATURES, grid=cfg.grid, seed=cfg.seed)
    control_top = float(top_mean(final.score(control))) if not control.empty else float("nan")

    bench = {}
    for col in ("bm_orb5", "bm_orb15", "bm_vwap_reclaim"):
        sel = oos[oos[col]]
        ci = day_block_bootstrap_ci(sel[["day", "r"]], n=cfg.n_boot, seed=cfg.seed) \
            if len(sel) else (np.nan, np.nan)
        bench[col] = {"n": int(len(sel)), "mean_r": float(sel["r"].mean()) if len(sel) else None,
                      "ci": list(ci)}
        trial(f"bench:{col}", "benchmarks", f"benchmark {col}", {})

    oos_days = sorted(oos["day"].unique())
    selected = oos[oos["pred_edge_r"] >= p.theta_entry_r]
    daily, sim = _sim_daily(selected, oos_days, p)
    daily_2x, _ = _sim_daily(selected.assign(r=selected["r"] - selected["cost_r"]), oos_days, p)

    years = pd.Series([pd.Timestamp(d).year for d in daily.index], index=daily.index)
    by_year = daily.groupby(years).mean()

    vix = pd.Series({d: ds.prior_vix(d) for d in research_days}).dropna()
    regs = regime_labels(vix, vix_tercile_thresholds(vix))
    tops = _top(oos).assign(regime=lambda d: regs.reindex(d["day"]).to_numpy())
    regimes_ok = sum(
        1 for _, g in tops.groupby("regime")
        if day_block_bootstrap_ci(g[["day", "r"]], n=cfg.n_boot, seed=cfg.seed)[0] > 0
    )

    # 9-config family: same selections, each config's realized R (PBO + same-sign, R2-10)
    key = ["symbol", "day", "entry_time"]
    sel_keys = selected[[*key, "pred_edge_r"]]
    cols, family_means = [], {}
    for sm, tl in CONFIG_FAMILY:
        name = config_name(sm, tl)
        trial(f"label:{name}", "label_configs", f"label config {name}", {"stop": sm, "time": tl})
        fam = cands[cands["config"] == name].merge(sel_keys, on=key)
        family_means[name] = float(fam["r"].mean()) if len(fam) else float("nan")
        d, _ = _sim_daily(fam, oos_days, p)
        cols.append(d.to_numpy())
    pbo = pbo_cscv(np.column_stack(cols), n_partitions=p.cscv_partitions) if cols else 1.0
    prim_sign = np.sign(family_means[config_name(*PRIMARY_CONFIG)])
    same_sign = all(np.sign(v) == prim_sign for v in family_means.values() if np.isfinite(v))

    sd = float(daily.std(ddof=1))
    sr = float(daily.mean() / sd) if sd > 0 else 0.0
    n_trials = dsr_trial_count(ledger)
    dsr = deflated_sharpe(sr, sharpe_std=float(np.sqrt((1 + 0.5 * sr**2) / max(len(daily), 2))),
                          n_trials=n_trials, n_obs=len(daily))

    fill_check = {"n": 0, "note": "no quotes available"}
    sample = selected.head(cfg.fill_check_trades)
    bar_r, quote_r = {}, {}
    for i, row in sample.iterrows():
        sess = session(row["day"])
        q_end = min(row["entry_time"] + pd.Timedelta(minutes=PRIMARY_CONFIG[1]), sess.t_exit)
        q = ds.quotes(row["symbol"], row["day"], start=row["entry_time"] - pd.Timedelta(minutes=2),
                      end=q_end + pd.Timedelta(minutes=1))
        if q is None or q.empty:
            continue
        f = quote_path_fill(q, decision_t=row["entry_time"], stop=row["stop"],
                            target=row["target"], time_limit_min=PRIMARY_CONFIG[1],
                            t_exit=sess.t_exit, fee_bps=p.fee_bps_per_side)
        if f.filled:
            bar_r[i], quote_r[i] = row["r"], f.r
    if bar_r:
        fill_check = compare_fill_paths(pd.Series(bar_r), pd.Series(quote_r))

    seal.open(holdout_days)
    hold_cands, _ = build_candidates(ds, holdout_days, cfg, configs=[PRIMARY_CONFIG],
                                     with_control=False)
    hold_daily = pd.Series(dtype=float)
    if not hold_cands.empty:
        hold_primary = hold_cands[hold_cands["config"] == config_name(*PRIMARY_CONFIG)]
        scored = final.score(hold_primary)
        hold_daily, _ = _sim_daily(scored[scored["pred_edge_r"] >= p.theta_entry_r],
                                   holdout_days, p)
    rng = np.random.default_rng(cfg.seed + 7)
    if len(hold_daily):
        boot = np.array([rng.choice(hold_daily.to_numpy(), len(hold_daily)).mean()
                         for _ in range(cfg.n_boot)])
        hold_p = float((boot >= daily.mean()).mean())
    else:
        hold_p = 0.0

    n_signal_days = int(selected["day"].nunique())
    inputs = PassInputs(
        power_pass_025=cfg.power_pass_025, power_null=cfg.power_null,
        n_signal_days=n_signal_days, top_decile_ci_lo=rep["top_ci"][0],
        spread_ci_lo=rep["spread_ci"][0], slope_ci_lo=rep["slope_ci"][0],
        placebo_shuffle_p=p_shuffle, placebo_random_p=p_random,
        beats_control_top_decile=bool(rep["top_ci"][0] > control_top),
        tradesim_ci_lo=_ci_lo(daily, cfg.n_boot, cfg.seed),
        tradesim_survives_2x=bool(daily_2x.mean() > 0),
        frac_years_positive=float((by_year > 0).mean()) if len(by_year) else 0.0,
        regimes_ci_lo_positive=regimes_ok, dsr_prob=dsr, pbo=pbo,
        holdout_mean=float(hold_daily.mean()) if len(hold_daily) else float("nan"),
        holdout_vs_oos_p=hold_p, label_family_same_sign=bool(same_sign),
        any_precost_monotonic_feature=any_precost,
    )
    verdict = evaluate(inputs, p)

    report = {
        "run_id": rid,
        "verdict": verdict["verdict"],
        "conditions_informational": conditions(inputs),
        "inputs": asdict(inputs),
        "data": {
            "research_days": len(research_days), "holdout_days": len(holdout_days),
            "candidates_primary": int(len(primary)), "candidates_all_configs": int(len(cands)),
            "control_candidates": int(len(control)), "in_play_name_days":
                int(primary.groupby(["symbol", "day"]).ngroups),
            "median_cost_r": float(primary["cost_r"].median()),
            "effective_n": effective_n(oos),
        },
        "model": {"folds": [asdict(f) for f in folds], "decile_means":
                  rep["decile_means"].round(4).to_dict()},
        "trade_sim": {"executed": getattr(sim, "executed", 0),
                      "dropped_pdt": getattr(sim, "dropped_pdt", 0),
                      "mean_daily_return": float(daily.mean()), "sharpe_daily": sr},
        "family_mean_r": family_means, "benchmarks": bench, "feature_sorts": feat_sorts,
        "fill_path_check": fill_check, "dsr_trials": n_trials,
        "cost_sorting_diagnostic": cost_diag,
        "note": "Conditions are informational unless verdict is PASS/ESCALATE/STOP; "
                "POWER_NOT_MET means results may not be read (§3 D).",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    if cfg.save_oos:
        oos.to_parquet(out / "oos_primary.parquet")
    return report
