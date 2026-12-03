#!/usr/bin/env python3
"""Run the §3 D planted-signal power analysis on synthetic books and save the results.

Usage: python scripts/intraday_power.py [--reps 20] [--research-days 1500] [--holdout-days 252]
Writes docs/results/power_synthetic_<stamp>.{csv,json} (summary) and _reps.csv (per replicate).
This uses synthetic data only — it measures the decision rule's power, not a strategy edge.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd

from intraday.power_harness import HarnessConfig, run_once


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--research-days", type=int, default=1500)
    ap.add_argument("--holdout-days", type=int, default=252)
    ap.add_argument("--per-day", type=int, default=40)
    ap.add_argument("--edges", default="0,0.15,0.25,0.40")
    ap.add_argument("--out", default="docs/results")
    args = ap.parse_args()

    cfg = HarnessConfig(n_days_research=args.research_days, n_days_holdout=args.holdout_days,
                        per_day=args.per_day)
    edges = [float(x) for x in args.edges.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    rows, t0 = [], time.time()
    for e in edges:
        for r in range(args.reps):
            res = run_once(e, 1000 * r + int(e * 100), cfg)
            rows.append(res)
            print(f"[{time.time() - t0:7.0f}s] edge={e:.2f} rep={r:02d} passed={res['passed']} "
                  f"trades={res['trades_executed']} pdt_drop={res['dropped_pdt']}", flush=True)
            pd.DataFrame(rows).to_csv(out / f"power_synthetic_{stamp}_reps.csv", index=False)

    df = pd.DataFrame(rows)
    bool_cols = [c for c in df.columns if df[c].dtype == bool]
    summary = df.groupby("edge_r")[bool_cols].mean()
    no_pbo = df.drop(columns=["pbo<0.2"])
    summary["P(PASS) excl. PBO proxy"] = no_pbo.groupby("edge_r").apply(
        lambda g: g[[c for c in bool_cols if c not in ("passed", "pbo<0.2")]].all(axis=1).mean()
    )
    summary["median_trades"] = df.groupby("edge_r")["trades_executed"].median()
    summary["median_dropped_pdt"] = df.groupby("edge_r")["dropped_pdt"].median()
    summary["n_reps"] = df.groupby("edge_r").size()
    summary.to_csv(out / f"power_synthetic_{stamp}.csv")
    meta = {"config": {k: v for k, v in vars(cfg).items() if k not in ("grid", "params")},
            "edges": edges, "reps": args.reps, "elapsed_s": round(time.time() - t0),
            "note": "synthetic; label-family same-sign assumed; PBO over theta variants (proxy)"}
    (out / f"power_synthetic_{stamp}.json").write_text(json.dumps(meta, indent=2, default=str))
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
