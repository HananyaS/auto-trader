# Intraday Stocks-in-Play POC — implementation guide

Active plan: [`intraday_spec.md`](intraday_spec.md) (v0.4). Pre-registration:
[`DECISIONS.md`](DECISIONS.md). Red-team: [`REDTEAM_v0.4.md`](REDTEAM_v0.4.md). Trial log:
[`RESEARCH_LOG.md`](RESEARCH_LOG.md) + `trials.jsonl`. Branch: `intraday-poc`.

The daily-bar system in `autotrader/` (Phase 5 daily cross-sectional work) is superseded but kept
intact; nothing was deleted.

## Module map (`intraday/`)
| Spec | Module | What it does |
|---|---|---|
| §3a | `config.py` | frozen `POCParams` mirroring DECISIONS.md |
| §2 | `data.py` | Alpaca SIP bars/quotes (RAW, injectable client), 200/min rate limiter, pull-plan budget, EDGAR Form 25 parser, Gate 0 coverage |
| §2 | `universe.py` | RVOL5, in-play rule, ≥14 prior sessions, top-N |
| §64-68 | `session.py` | NYSE calendar (holidays, half-days), T_exit, candidate grid |
| §70-72 | `volatility.py` | causal ATR source (prior-day ATR14) |
| §69, §82-84 | `labeling.py` | long-only triple barrier on end-stamped minute bars; strict target, gap-through stops, same-bar → stop; uniqueness |
| §3 | `pipeline.py` | candidates → features + context (gap, quoted spread, RVOL-by-TOD, RVOL5) + pre-cost/gross/net R + `cost_r`/`cost_r_ex_ante` per in-play name-day, for the 9-config label family; halt guard |
| §75-78 | `spread.py` | stratified spread model + stop-event tail + validation gate |
| §79-88 | `fills.py` | entry limit, stop never-better, impact term, conservatism checks |
| §90, §94 | `features.py` | causal feature registry + `causality_ok` |
| §3 A, §4 | `sorts.py` | decile sorts with vectorized day-block bootstrap; design effect |
| §3 B | `gbm.py` | meta-label GBM, 6-block expanding walk-forward, 20-config grid, isotonic calibration |
| §3 C | `placebos.py` | within-bucket shuffle, same-day random entry, permutation p |
| §3 D | `power.py`, `power_harness.py` | planted edges (absolute net) + full-chain power analysis |
| §3 G | `tradesim.py` | event-time sim, K concurrency, PDT cap, sizing caps |
| §109 | `regime.py` | VIX-tercile regimes (ex-ante thresholds) |
| §4 | `stats.py`, `pass_rule.py` | DSR, PBO/CSCV; PASS/ESCALATE/STOP/INCONCLUSIVE/POWER_NOT_MET |
| §114 | `trial_log.py` | append-only trial ledger; DSR trial count |
| §79-86, H2 | `quotepath.py` | quote-path fills (latency, entry limit, bid-proxy stop/target, R2-13) + bar-vs-quote conservatism check |
| §2-§4 | `run_poc.py` | **end-to-end orchestrator** over any `DataSource`: holdout seal → in-play + control → 9-config labels → GBM walk-forward → sorts/placebos/control/benchmarks → PDT sim + 2× costs → years/regimes/DSR/PBO/same-sign → holdout (once) → fill check → verdict + report |
| §2 | `alpaca_source.py` | Alpaca-backed `DataSource` (cached, resumable, page-charged to the shared rate limit) + `alpaca_universe` (active + inactive assets) |
| — | `synth.py` | synthetic bars, candidate books, `SyntheticMarket` (deterministic `DataSource`) |

Conventions: bars are **end-stamped, naive US/Eastern** (R2-1); prices RAW; all R values are per
share relative to the stop distance; `r` is net of costs, `r_gross` before costs.

## How to run
```bash
python3 -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 python3 -m pytest tests/intraday     # offline, synthetic
python3 scripts/intraday_power.py --reps 20 --research-days 1500 --holdout-days 252
# end-to-end on the synthetic NULL market (identical code path to the real run)
OMP_NUM_THREADS=2 python3 scripts/intraday_run.py --source synthetic
# real data (session with egress to data.alpaca.markets, keys in .env, ≤100 req/min)
OMP_NUM_THREADS=2 python3 scripts/intraday_run.py --source alpaca --start 2019-01-02 --end 2025-12-31
```
Each run writes `docs/results/run_<source>_<stamp>/` with `REPORT.md`, `report.json`, its own
`trials.jsonl` (DSR count) and `holdout_seal.json`. Set `OMP_NUM_THREADS` (HistGradientBoosting
busy-waits; oversubscription slowed one run 20×).

## Order of operations before any real result is read (spec §3 D, §114)
1. Owner signs off DECISIONS.md, including the **open R2-9 PDT-budget decision**.
2. Gate 0 on real data (`data.gate0_coverage` with EDGAR Form 25 + Alpaca SIP); fail ⇒ flat files.
3. Pull the quote calibration sample; fit `SpreadModel`; it must pass `spread.validate`.
4. Run the planted-signal power check with the calibrated pipeline; require
   P(PASS | +0.25R) ≥ 0.70 and P(PASS | null) ≤ 0.05. Log in RESEARCH_LOG.
5. Only then run the real walk-forward, logging every OOS trial in `trials.jsonl`.
6. Open the sealed holdout once.

## Not runnable from the build sandbox
`data.alpaca.markets`, `www.sec.gov`, and `nasdaqtrader.com` are blocked there and no Alpaca keys
are configured, so steps 2–6 need a machine with keys and egress. Everything else is implemented
and tested offline.
