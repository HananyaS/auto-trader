# RESEARCH_LOG.md — trial log

Append-only. Every analysis that looks at out-of-sample data is a **trial** and MUST be logged
here before results are interpreted (spec §114, §144). The deflated-Sharpe trial count is derived
from this log (red-team H3). Do not edit past entries; add new rows.

Columns: date · trial_id · description · config (label/params) · dataset (train block / OOS block /
holdout) · trial_family · result_ref (RESULTS/… path) · notes.

## Pre-registered trial families (counted toward DSR)
- `label_configs` — 9 (stop {0.75,1,1.5}×ATR × time {30,60,120}); primary = 1×ATR/60min.
- `model_free_sorts` — one per feature (§3 A).
- `robustness_perturbations` — ±20–30% on each pre-registered param (§3 F).
- `benchmarks` — ORB 5/15, VWAP-reclaim (§3 E).
- `gbm_walkforward` — the meta-label model across 6 OOS blocks (§3 B) — counts once.

## Power pre-check (must pass before reading any real result — §3 D)
| date | planted edge | P(PASS) | P(PASS \| null) | verdict |
|---|---|---|---|---|
| 2026-12-03 (synthetic, cost_r=0.3, 1500d) | +0.25R | **0.05** (0.10 excl. PBO proxy) | 0/20 (95% UB ≈0.14) | **NOT MET** — binding gate is "survives 2× costs" (R2-11); see `results/POWER_SYNTHETIC.md` |
| 2026-12-03 (same run) | +0.40R | 0.10 (0.95 excl. PBO proxy) | — | min detectable edge ≈ +0.40R at this cost burden |

## Trials
| date | trial_id | description | config | dataset | family | result_ref | notes |
|---|---|---|---|---|---|---|---|
| _pending_ | — | — | — | — | — | — | first run not yet executed |
