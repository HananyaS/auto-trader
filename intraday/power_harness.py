"""Full-pipeline planted-signal power analysis (§3 D) on synthetic candidate books.

For each planted edge size (absolute NET R on a fixed feature rule, red-team R2-8) and each
replicate, run the POC analysis chain on a synthetic book and evaluate every §4 condition:

  walk-forward GBM -> decile sorts (top / spread / slope CIs) -> placebos (shuffle, random entry)
  -> control-sample top decile -> PDT-constrained trade sim (+ 2x costs) -> calendar years
  -> VIX-tercile regimes -> deflated Sharpe -> PBO (theta variants) -> sealed holdout.

Report: detection rate per condition and P(PASS) per edge. The §3 D requirement (before reading
any real result) is P(PASS | +0.25R) >= 0.70 and P(PASS | null) <= 0.05.

Synthetic stand-ins (flagged in the output): label-family same-sign is assumed (not simulated);
PBO is computed across theta-threshold variants; regimes use synthetic iid VIX.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from intraday.config import PARAMS, POCParams
from intraday.gbm import GRID, train_predictor, walk_forward_gbm
from intraday.pass_rule import PassInputs, conditions
from intraday.placebos import permutation_p, random_entry_outcomes, shuffle_labels_within_bucket
from intraday.power import plant_edge
from intraday.regime import regime_labels, vix_tercile_thresholds
from intraday.sorts import sort_report
from intraday.stats import day_block_bootstrap_ci, deflated_sharpe, pbo_cscv
from intraday.synth import feature_book
from intraday.tradesim import simulate

FEATS = ["x1", "x2"]
LIGHT_GRID = [dict(g, max_iter=60) for g in GRID[:2]]


@dataclass(frozen=True)
class HarnessConfig:
    n_days_research: int = 600
    n_days_holdout: int = 150
    per_day: int = 40
    cost_r: float = 0.3  # R2-5 realistic per-trade cost burden
    rule_quantile: float = 0.9  # fixed planted rule: x1 >= q90
    n_boot: int = 500
    n_perm: int = 200
    n_trials_dsr: int = 41  # 9 label cfgs + ~8 feature sorts + ~20 perturbations + 3 bm + 1 gbm
    theta_grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
    days_per_year: int = 252
    grid: list = field(default_factory=lambda: LIGHT_GRID)
    params: POCParams = PARAMS


def _to_trades(scored: pd.DataFrame) -> pd.DataFrame:
    """Turn scored candidates into trade-sim rows (synthetic timing; 0.5% risk per share)."""
    t = scored.reset_index(drop=True).copy()
    k = t.groupby("day").cumcount().to_numpy()
    base = pd.Timestamp("2020-01-01") + pd.to_timedelta(t["day"].to_numpy(), unit="D")
    t["entry_time"] = base + pd.to_timedelta(35 + 5 * (k % 60), unit="m")
    t["exit_time"] = t["entry_time"] + pd.Timedelta(minutes=30)
    t["symbol"] = [f"S{i}" for i in range(len(t))]
    t["entry_price"], t["stop"], t["volume"] = 20.0, 19.9, 1_000_000.0
    return t


def _daily(sim, all_days) -> pd.Series:
    return sim.daily_returns.reindex(sorted(set(all_days)), fill_value=0.0)


def _ci_lo_daily(daily: pd.Series, n_boot: int, seed: int) -> float:
    df = pd.DataFrame({"day": daily.index, "r": daily.to_numpy()})
    return day_block_bootstrap_ci(df, n=n_boot, seed=seed)[0]


def run_once(edge_r: float, seed: int, cfg: HarnessConfig) -> dict:
    p = cfg.params
    n_total = cfg.n_days_research + cfg.n_days_holdout
    book = feature_book(n_total, cfg.per_day, signal=0.0, cost_r=cfg.cost_r, seed=seed)
    rule = book["x1"] >= book["x1"].quantile(cfg.rule_quantile)
    if edge_r > 0:
        book, _ = plant_edge(book, rule, edge_r, mode="absolute", seed=seed)
    research = book[book["day"] < cfg.n_days_research]
    holdout = book[book["day"] >= cfg.n_days_research]

    oos, _ = walk_forward_gbm(research, FEATS, grid=cfg.grid, seed=seed)
    rep = sort_report(oos, "pred_edge_r", n_boot=cfg.n_boot, seed=seed)

    def top_mean(df):
        return df.loc[df["pred_edge_r"] >= df["pred_edge_r"].quantile(0.9), "r"].mean()

    p_shuffle = permutation_p(top_mean, oos, shuffle_labels_within_bucket, n=cfg.n_perm, seed=seed)
    p_random = permutation_p(top_mean, oos, random_entry_outcomes, n=cfg.n_perm, seed=seed)

    final = train_predictor(research, FEATS, grid=cfg.grid, seed=seed)
    control = final.score(feature_book(cfg.n_days_research // 4, cfg.per_day, signal=0.0,
                                       cost_r=cfg.cost_r, seed=seed + 10_000))
    control_top = top_mean(control)

    oos_days = sorted(oos["day"].unique())
    sim = simulate(_to_trades(oos), p)
    daily = _daily(sim, oos_days)
    costly = _to_trades(oos).assign(r=lambda d: d["r"] - cfg.cost_r)  # 2x total cost
    daily_2x = _daily(simulate(costly, p), oos_days)

    years = pd.Series(daily.index // cfg.days_per_year, index=daily.index)
    by_year = daily.groupby(years).mean()

    rng = np.random.default_rng(seed + 20_000)
    vix = pd.Series(rng.uniform(10, 40, n_total))
    th = vix_tercile_thresholds(vix.iloc[: cfg.n_days_research])
    reg = regime_labels(vix, th)
    oos_reg = oos.assign(regime=reg.reindex(oos["day"]).to_numpy())
    top_rows = oos_reg[oos_reg["pred_edge_r"] >= oos_reg["pred_edge_r"].quantile(0.9)]
    regimes_ok = 0
    for _name, g in top_rows.groupby("regime"):
        if day_block_bootstrap_ci(g[["day", "r"]], n=cfg.n_boot, seed=seed)[0] > 0:
            regimes_ok += 1

    sd = float(daily.std(ddof=1))
    sr = float(daily.mean() / sd) if sd > 0 else 0.0
    t_obs = len(daily)
    dsr = deflated_sharpe(sr, sharpe_std=math.sqrt((1 + 0.5 * sr**2) / max(t_obs, 2)),
                          n_trials=cfg.n_trials_dsr, n_obs=t_obs)

    trades = _to_trades(oos)
    mat = np.column_stack([
        _daily(simulate(trades, replace(p, theta_entry_r=th_)), oos_days).to_numpy()
        for th_ in cfg.theta_grid
    ])
    pbo = pbo_cscv(mat, n_partitions=p.cscv_partitions)

    hold_scored = final.score(holdout)
    hold_days = sorted(hold_scored["day"].unique())
    hold_daily = _daily(simulate(_to_trades(hold_scored), p), hold_days)
    hb = np.random.default_rng(seed + 30_000)
    boot = np.array([hb.choice(hold_daily.to_numpy(), len(hold_daily)).mean()
                     for _ in range(cfg.n_boot)])
    holdout_vs_oos_p = float((boot >= daily.mean()).mean())

    precost = sort_report(oos, "x1", r_col="r_gross", n_boot=cfg.n_boot, seed=seed)
    n_signal_days = int(oos.loc[oos["pred_edge_r"] >= p.theta_entry_r, "day"].nunique())

    inputs = PassInputs(
        power_pass_025=1.0, power_null=0.0, n_signal_days=n_signal_days,
        top_decile_ci_lo=rep["top_ci"][0], spread_ci_lo=rep["spread_ci"][0],
        slope_ci_lo=rep["slope_ci"][0], placebo_shuffle_p=p_shuffle, placebo_random_p=p_random,
        beats_control_top_decile=bool(rep["top_ci"][0] > control_top),
        tradesim_ci_lo=_ci_lo_daily(daily, cfg.n_boot, seed),
        tradesim_survives_2x=bool(daily_2x.mean() > 0),
        frac_years_positive=float((by_year > 0).mean()), regimes_ci_lo_positive=regimes_ok,
        dsr_prob=dsr, pbo=pbo, holdout_mean=float(hold_daily.mean()),
        holdout_vs_oos_p=holdout_vs_oos_p, label_family_same_sign=True,
        any_precost_monotonic_feature=bool(precost["spread_ci"][0] > 0),
    )
    conds = conditions(inputs)
    conds["min_signal_days"] = n_signal_days >= p.min_signal_days
    return {
        "edge_r": edge_r, "seed": seed, "passed": all(conds.values()), **conds,
        "n_signal_days": n_signal_days, "trades_executed": sim.executed,
        "dropped_pdt": sim.dropped_pdt, "mean_daily_ret": float(daily.mean()),
        "dsr_prob": dsr, "pbo": pbo,
    }


def power_analysis(
    edges=(0.0, 0.15, 0.25, 0.40), reps: int = 20, cfg: HarnessConfig | None = None,
    seed: int = 0, progress=None,
) -> pd.DataFrame:
    """Detection rate of each condition + P(PASS) per planted edge (rows = edges)."""
    cfg = cfg or HarnessConfig()
    rows = []
    for e in edges:
        for r in range(reps):
            rows.append(run_once(e, seed + 1000 * r + int(e * 100), cfg))
            if progress:
                progress(e, r, rows[-1])
    df = pd.DataFrame(rows)
    rate_cols = [c for c in df.columns if df[c].dtype == bool]
    summary = df.groupby("edge_r")[rate_cols].mean()
    summary["n_reps"] = df.groupby("edge_r").size()
    summary["median_trades"] = df.groupby("edge_r")["trades_executed"].median()
    summary["median_dropped_pdt"] = df.groupby("edge_r")["dropped_pdt"].median()
    return summary
