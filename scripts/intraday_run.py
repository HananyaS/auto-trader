#!/usr/bin/env python3
"""End-to-end POC run (docs/intraday_spec.md v0.4, §2-§4) -> report.json + REPORT.md.

Synthetic (works anywhere, exercises the identical code path; a NULL market by default):
  OMP_NUM_THREADS=2 python3 scripts/intraday_run.py --source synthetic
Real (needs a session with egress to data.alpaca.markets and ALPACA_API_KEY/SECRET in .env,
ALPACA_DATA_REQ_PER_MIN<=100 because the paper account is shared):
  OMP_NUM_THREADS=2 python3 scripts/intraday_run.py --source alpaca --start 2019-01-02 \
      --end 2025-12-31 [--symbols-file syms.txt]

Each run writes to its own directory (the holdout seal there allows exactly one opening) and logs
every OOS look to that run's trials.jsonl, from which the DSR trial count is derived.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path


def _load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _fmt_ci(ci) -> str:
    lo, hi = ci
    return f"[{lo:+.3f}, {hi:+.3f}]"


def write_markdown(rep: dict, path: Path, meta: dict) -> None:
    x = rep["inputs"]
    lines = [
        f"# Intraday POC run `{rep['run_id']}`",
        "",
        f"- Source: **{meta['source']}** ({meta['detail']})",
        f"- Span: {meta['start']} → {meta['end']}; research days {rep['data']['research_days']}, "
        f"sealed holdout {rep['data']['holdout_days']} (opened once)",
        f"- Wall time: {meta['minutes']:.1f} min",
        "",
        f"## Verdict: **{rep['verdict']}**",
        "",
        rep["note"],
        "",
        f"Power inputs (from the §3 D pre-check): P(PASS | +0.25R) = {x['power_pass_025']}, "
        f"P(PASS | null) = {x['power_null']}.",
        "",
        "## §4 conditions (informational unless the verdict is PASS/ESCALATE/STOP)",
        "",
        "| condition | ok |",
        "|---|---|",
    ]
    conds = rep["conditions_informational"]
    lines += [f"| {k} | {'✅' if v else '❌'} |" for k, v in conds.items()]
    d, ts = rep["data"], rep["trade_sim"]
    diag = rep["cost_sorting_diagnostic"]
    lines += [
        "",
        "## Data",
        "",
        f"- In-play name-days: {d['in_play_name_days']}; primary-config candidates "
        f"{d['candidates_primary']}; all 9 configs {d['candidates_all_configs']}; "
        f"control candidates {d['control_candidates']}",
        f"- Median cost per trade: {d['median_cost_r']:.3f} R",
        f"- Effective N (day clustering): n={d['effective_n']['n']}, "
        f"deff={d['effective_n']['deff']:.2f}, n_eff={d['effective_n']['n_eff']:.0f}",
        "",
        "## Model / sorts (OOS walk-forward, primary config s1_t60)",
        "",
        f"- Top decile net R CI: lo={x['top_decile_ci_lo']:+.3f}; spread CI lo="
        f"{x['spread_ci_lo']:+.3f}; slope CI lo={x['slope_ci_lo']:+.3f}",
        f"- Placebos (§4, on mid-to-mid R per R2-14): shuffle p={x['placebo_shuffle_p']:.3f}, "
        f"random-entry p={x['placebo_random_p']:.3f}; beats control: "
        f"{x['beats_control_top_decile']}",
        f"- Net-R placebos (diagnostic only; cost sorting inflates them): shuffle p="
        f"{diag['net_placebo_shuffle_p']:.3f}, random-entry p={diag['net_placebo_random_p']:.3f}",
        f"- Model score on mid-to-mid R: top {_fmt_ci(diag['precost_top_ci'])}, "
        f"spread {_fmt_ci(diag['precost_spread_ci'])}, slope {_fmt_ci(diag['precost_slope_ci'])}",
        "- Decile means (net R): "
        + ", ".join(f"{v:+.3f}" for v in rep["model"]["decile_means"].values()),
        "",
        "## Trade sim (PDT ≤ 3 day-trades / 5 sessions, θ = 0.10R)",
        "",
        f"- Executed {ts['executed']}, dropped by PDT {ts['dropped_pdt']}; mean daily return "
        f"{ts['mean_daily_return']:+.5f}, daily Sharpe {ts['sharpe_daily']:+.3f}",
        f"- CI lo {x['tradesim_ci_lo']:+.5f}; survives 2× costs: {x['tradesim_survives_2x']}",
        f"- Years positive {x['frac_years_positive']:.0%}; regimes with CI lo > 0: "
        f"{x['regimes_ci_lo_positive']}/3",
        f"- DSR prob {x['dsr_prob']:.3f} (trials={rep['dsr_trials']}); PBO over 9 label configs "
        f"{x['pbo']:.3f}; label family same sign: {x['label_family_same_sign']}",
        f"- Holdout mean daily return {x['holdout_mean']:+.5f} (p below OOS "
        f"{x['holdout_vs_oos_p']:.3f})",
        "",
        "## Label family (mean net R of the selected trades under each config)",
        "",
        "| config | mean R |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v:+.3f} |" for k, v in rep["family_mean_r"].items()]
    fc = rep["fill_path_check"]
    lines += ["", "## Bar vs quote fill path (red-team H2)", ""]
    if fc.get("n"):
        lines.append(f"- n={fc['n']}, mean(bar − quote) = {fc['mean_diff_r']:+.4f} R, median "
                     f"{fc['median_diff_r']:+.4f} R, bar better by >0.02R in "
                     f"{fc['frac_bar_better']:.0%}; conservative: {fc['passed']}")
    else:
        lines.append("- not run (no quotes)")
    lines += ["", "## Model-free pre-cost feature sorts (Bonferroni)", "",
              "| feature | spread CI | slope CI | monotonic |", "|---|---|---|---|"]
    for f, v in rep["feature_sorts"].items():
        lines.append(f"| {f} | {_fmt_ci(v['precost_spread_ci'])} | "
                     f"{_fmt_ci(v['precost_slope_ci'])} | {v['monotonic']} |")
    lines += ["", "## Benchmarks (net R, OOS)", "", "| benchmark | n | mean R | CI |",
              "|---|---|---|---|"]
    for k, v in rep["benchmarks"].items():
        mean = f"{v['mean_r']:+.3f}" if v["mean_r"] is not None else "—"
        lines.append(f"| {k} | {v['n']} | {mean} | {_fmt_ci(v['ci'])} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "alpaca"], default="synthetic")
    ap.add_argument("--start", default="2022-01-03")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--holdout-days", type=int, default=252)
    ap.add_argument("--n-symbols", type=int, default=40, help="synthetic only")
    ap.add_argument("--drift", type=float, default=0.0, help="synthetic in-play drift / min")
    ap.add_argument("--symbols-file", help="alpaca: one symbol per line (default: asset list)")
    ap.add_argument("--grid-size", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--power-pass-025", type=float, default=0.05)
    ap.add_argument("--power-null", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/results")
    args = ap.parse_args()

    from intraday.gbm import GRID
    from intraday.run_poc import RunConfig, run

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{args.source}_{stamp}"
    out = Path(args.out) / f"run_{run_id}"
    if args.source == "synthetic":
        from intraday.synth import SyntheticMarket

        ds = SyntheticMarket(args.start, args.end, n_symbols=args.n_symbols,
                             inplay_drift_per_min=args.drift, seed=args.seed)
        detail = f"null market, {args.n_symbols} symbols" if not args.drift \
            else f"planted in-play drift {args.drift}/min, {args.n_symbols} symbols"
    else:
        _load_env()
        from intraday.alpaca_source import AlpacaDataSource, alpaca_universe

        if args.symbols_file:
            syms = [s.strip() for s in Path(args.symbols_file).read_text().split() if s.strip()]
        else:
            syms = alpaca_universe()
        ds = AlpacaDataSource(syms, args.start, args.end)
        detail = f"Alpaca SIP, {len(syms)} symbols"

    t0 = time.time()
    rep = run(ds, RunConfig(out_dir=out, holdout_days=args.holdout_days,
                            grid=GRID[: args.grid_size], n_boot=args.n_boot, n_perm=args.n_perm,
                            power_pass_025=args.power_pass_025, power_null=args.power_null,
                            seed=args.seed, run_id=run_id))
    meta = {"source": args.source, "detail": detail, "start": args.start, "end": args.end,
            "minutes": (time.time() - t0) / 60}
    write_markdown(rep, out / "REPORT.md", meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{rep['verdict']}  ->  {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
