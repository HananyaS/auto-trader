# §3 D power pre-check — synthetic, 2026-12-03

**Verdict: POWER REQUIREMENT NOT MET** — P(PASS | +0.25R) = **0.05** (required ≥ 0.70).
This is a synthetic run that measures the decision rule, not any strategy. Raw outputs:
`power_synthetic_20261203T001848Z.{csv,json}` and `_reps.csv`.

## Setup
1,500 research days (~6 years) + a 252-day sealed holdout, 40 candidates/day, cost burden
**0.3R per trade** (from red-team R2-5, measured with the uncalibrated spread placeholder).
Absolute net edges were planted on the rule x1 ≥ q90 (R2-8). The full §4 chain ran:
walk-forward GBM → sorts → placebos → control → PDT trade sim → 2× costs → years → regimes →
DSR (41 trials) → PBO → holdout. 20 replicates per edge.

## Detection rate per condition
| condition | null | +0.15R | +0.25R | +0.40R |
|---|---|---|---|---|
| top decile / spread / slope CI > 0 | 0.00 | 1.00 | 1.00 | 1.00 |
| beats both placebos | ≤0.05 | 1.00 | 1.00 | 1.00 |
| beats control top decile | 0.10 | 1.00 | 1.00 | 1.00 |
| trade-sim CI lo > 0 | 0.00 | 0.85 | 1.00 | 1.00 |
| **trade sim survives 2× costs** | 0.05 | **0.00** | **0.10** | 1.00 |
| years ≥ 70% positive | 0.00 | 0.90 | 1.00 | 1.00 |
| regimes ≥ 2 of 3 | 0.00 | 0.95 | 1.00 | 1.00 |
| DSR > 0.5 | 0.00 | 0.80 | 1.00 | 1.00 |
| PBO < 0.2 (θ-variant proxy) | 0.45 | 0.50 | 0.35 | 0.10 |
| holdout ≥ 0 and not below OOS | ~0.6 | ~0.85 | 1.00 | ~0.95 |
| **P(PASS)** | **0.00** | **0.00** | **0.05** | **0.10** |
| P(PASS) excluding PBO proxy | 0.00 | 0.00 | 0.10 | 0.95 |

Median trades executed vs dropped by PDT, at +0.25R: **766 executed, 3,966 dropped**.

## What it means
1. **Statistical power is not the problem.** At 6 years of data every statistical test detects
   +0.25R essentially 100% of the time (sorts, placebos, control, trade-sim CI, years, regimes,
   DSR, holdout). The null passes 0/20.
2. **The binding gate is economics: "survives 2× costs".** A +0.25R edge net of 1× costs becomes
   +0.25 − 0.30 = **−0.05R** at 2× costs. So the 2× gate needs a net edge above one full cost
   unit (~0.3R here). With this cost burden, the 0.70 power target at +0.25R **cannot be met at
   any sample size**. The minimum detectable edge is about +0.40R.
3. **The spec's relaxation path can't fix this.** §3 D says to relax the holdout first, then the
   year rule. Neither binds; both are already ~100% at +0.25R. (Red-team R2-11.)
4. **The PBO proxy is noisy and edge-insensitive.** Its pass rate falls as the edge rises
   (0.50 → 0.10), consistent with R2-10: the θ-variant family is not a meaningful PBO family.
   The real PBO needs the 9-config label family.
5. **PDT shapes but doesn't kill detection.** About 0.6 trades/day execute and ~80% of
   qualifying signals are dropped. The trade-sim CI is still positive at +0.25R, but the dropped
   signals are where the money would be (R2-9).
6. **The null false-pass rate isn't certified yet.** 0/20 nulls passed, but the 95% upper bound
   is ≈ 0.14 > 0.05. Showing ≤ 5% needs ≥ 60 null replicates with no pass (R2-12).

## Owner decisions needed before any real run (spec forbids changing these after real results)
- **Cost burden:** measure median `cost_r` on the calibrated pipeline first. If it's ~0.3R, pick
  one: (a) lower cost per R, e.g. a wider stop scale or the 1.5×ATR family member as primary;
  (b) restate the 2× stress as a reported sensitivity rather than a PASS gate; or (c) accept
  +0.40R as the minimum detectable edge and restate the §3 D power target.
- **PBO family:** confirm the 9 label configs (R2-10).
- **PDT budget policy:** R2-9.
- **Null replicates:** run ≥ 60 null reps to certify the ≤ 5% false-pass bound (R2-12).
