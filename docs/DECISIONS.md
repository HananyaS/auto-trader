# DECISIONS.md — pre-registered parameters & thresholds

Per spec §3a and §114, these are fixed **before any run on real data**. Changing a value after
seeing real results invalidates the POC; only the §3 D power-relaxation path (holdout first, then
year rule) may change a value, logged in RESEARCH_LOG.md, with planted runs re-run.

Owner sign-off: _pending_ · Spec: `docs/intraday_spec.md` v0.4 · Red-team: `docs/REDTEAM_v0.4.md`

## Universe / in-play (§2, §3a)
| Parameter | Value |
|---|---|
| Exchange / type | Nasdaq + NYSE common stock |
| Min price (unadjusted, prior close) | $2 |
| RVOL5 window (prior sessions) | 14 |
| **Min prior sessions to be eligible** (red-team M3) | **14** — else excluded |
| R* (RVOL5, in-play on volume alone) | 5 |
| G* (abs gap) / R_min | 4% / 2 |
| N_max in-play names per day | 30 (top by RVOL5) |
| Control sample | random 20% of not-in-play, price ≥ $2, ADV ≥ $1M |

## Labeling (§3, §69–72)
| Parameter | Value |
|---|---|
| Direction | long-only |
| Primary label | stop 1×ATR, target 2R, time limit 60 min |
| Declared family (trials) | stop ∈ {0.75, 1, 1.5}×ATR × time ∈ {30, 60, 120} min (9) |
| **Opening-range window** (red-team L2) | **5 min** |
| ATR source | max(OR5 high−low, 0.5 × dailyATR14 / √78) |
| **dailyATR14 sessions** (red-team H1) | **≤ D−1 only** (never current in-play day) |
| Bars/session for √ scaling | 78 regular / use half-day count on half-days |
| Forced exit T_exit | close − 5 min (15:55 ET; 12:55 half-days) |
| Candidate grid | 5-min closes 09:35 → min(15:00, T_exit − time_limit) |

## Fills & costs (§3, §79–88, §3a)
| Parameter | Value |
|---|---|
| Latency | 300 ms |
| Entry limit | decision ask + 0.5 × spread |
| Stop fill | min(stop, bid); gap-through at actual bid |
| Same-bar stop & target | treat as stop |
| Target fill | only if a trade prints strictly through target |
| Time exit | bid at time limit |
| Fees + extra slippage | 5 bps per side |
| **Market-impact term** (red-team M4) | `k_impact · σ · √(Q/V)`, k_impact = 0.1 |
| Cost stress | 1.5× and 2× (spread + fees + impact) |

## Risk / trade sim (§3 G, §3a)
| Parameter | Value |
|---|---|
| Capital | $10,000 |
| Risk per trade | 0.5% equity; size = risk/(entry−stop), cap 25% equity & 1% of 5-min volume |
| K max concurrent | 4 |
| Max 1 open position per symbol | yes |
| θ entry threshold | predicted E[R] after costs ≥ +0.10R |
| **Account type / PDT** (red-team F1) | margin < $25k ⇒ **≤ 3 day-trades per rolling 5 business days**, enforced |

## Statistics (§3 A–D, §4, §3a)
| Parameter | Value |
|---|---|
| Unit of analysis | trading day; report effective N & design effect |
| Bootstrap / permutations | 2,000 day-block / 1,000 |
| Walk-forward | expanding, 6 sequential test blocks, 1-day embargo |
| Inner tuning grid | 20 configs, train-only, isotonic calibration in-fold |
| **CSCV partitions S** (red-team M5) | **16** |
| **DSR trial count** (red-team H3) | all OOS trials: 9 label configs + model-free feature sorts + robustness perturbations + benchmarks (logged) |
| Holdout | most recent 12 months, sealed, opened once |
| Min independent signal days | 150 (below ⇒ inconclusive) |
| **Regimes (PASS gate)** (red-team M2) | **prior-day VIX tercile (3)**; IWM-20d-trend = secondary reported split |
| Decision-rule power | P(PASS \| +0.25R) ≥ 70%; P(PASS \| null) ≤ 5% |
| Planted edges | +0.15R, +0.25R, +0.40R; propagated to realized P&L (red-team F2) |

## Round-2 resolutions (red-team R2-*)
| Item | Decision |
|---|---|
| Bar timestamp convention (R2-1) | end-stamped, tz-naive US/Eastern; decision at t uses bars ≤ t, monitoring bars > t |
| Target fill (R2-2) | high strictly > target |
| Gap-through stop (R2-7) | fill at min(stop, bar open) on the bar path |
| Walk-forward initial train | first of 7 equal contiguous chunks of research days; blocks 1–6 = OOS |
| "Deflated Sharpe > 0" (R2-3) | DSR probability > 0.5 (i.e. SR > E[max SR] given logged trials); report ≥ 0.95 too |
| Verdict logic (R2-4) | power < 0.70 or null > 0.05 ⇒ POWER_NOT_MET; < 150 signal days ⇒ INCONCLUSIVE; all pass ⇒ PASS; else power ≥ 0.80 ⇒ ESCALATE if any pre-cost monotonic feature, else STOP; else INCONCLUSIVE |
| Planted edges (R2-6) | defined on NET R; converted trades keep their own cost |
| Planted edge meaning (R2-8) | **absolute**: the fixed rule subset's mean NET R is raised to +0.15/+0.25/+0.40R (`plant_edge(mode="absolute")`) |
| PBO config family (R2-10) | the 9 declared label configs (§74); harness θ-variant PBO is a proxy only |
| PDT budget allocation (R2-9) | **OPEN — owner must decide before first run** (default implemented: earliest qualifying signal, θ = +0.10R) |
| Power target vs 2× cost gate (R2-11) | **OPEN — owner must decide before first run.** The synthetic pre-check at cost_r = 0.3 gives P(PASS\|+0.25R) = 0.05, bound by the 2× cost gate. Options: lower cost per R; make 2× a reported sensitivity; or restate the target edge (≈ +0.40R is detectable). Measure real median cost_r first |
| Null replicates (R2-12) | ≥ 60 null replicates in the power pre-check (rule of three for ≤ 5%) |
| Quote-path triggers (R2-13) | no trade prints in the pull plan ⇒ stop when bid ≤ stop (fill min(stop, bid)), target when bid > target (fill at target); trade prints used when available |
| Pre-cost structure (R2-14) | the ESCALATE input uses mid-to-mid `r_precost`, Bonferroni α = 0.05 / n_features, and monotonic = spread AND slope CIs exclude 0 with the same sign. A cost-sorting diagnostic (the same tests on `r_precost`) is reported with every run |
| **§4 placebos on pre-cost R (R2-14, owner decision 2026-12-06)** | both §4 placebo conditions (within day×TOD shuffle; same-day random entry) test the model's top-decile **mid-to-mid `r_precost`** (power harness: `r_gross`, which has no spread there). Net-R placebos are reported as a diagnostic only. All other §4 conditions are unchanged; top-decile **net** CI > 0 still binds |
| Regime proxy & profile (R2-15) | Alpaca path: prior VIX ⇒ SPY 20-day realized vol as of D−1; `rvol_tod` NaN. Synthetic path: AR(1) VIX, flat volume profile |
| Label family evaluation | the model selects on the primary config (s1_t60); each of the 9 configs re-labels the same selected candidates (same symbol/day/entry time) ⇒ daily-return matrix for PBO and the same-sign check |
| Holdout seal | `holdout_seal.json` in the run directory pins the holdout day list by SHA-256 and allows one opening; a run fails at start if that directory's holdout was already opened |
| Context features (model) | `gap` (open/prior close − 1), `quoted_spread` (modeled at t), `rvol_tod` (cumulative volume / prior-session profile at the same minute), `rvol5`, plus the price registry (adds ret_30, ret_60) |
| Halts (§86) | no entry if no print in the last 5 min; open positions exit on the first post-reopen bar (gap-through rule) |
| Spread model | **uncalibrated placeholder** (`pipeline.default_spread_frac`) until the quote calibration sample exists; no real-data result may be read before calibration + validation (§77-78) |
| Cost/risk burden (R2-5) | `cost_r` reported per candidate; median cost_r must be stated in RESEARCH_LOG before the first real run |

## GBM meta-label (§3 B) — `intraday/gbm.py`
| Item | Decision |
|---|---|
| Model | sklearn HistGradientBoostingClassifier (NaN-native), early stopping off |
| Meta-label | win = gross R > 0 on the primary label config |
| Inner grid (20, fixed) | learning_rate {0.05, 0.1} × max_depth {2, 3} × min_samples_leaf {20, 50, 100, 200, 400}; max_iter 150; l2 1.0 |
| Inner CV | GroupKFold(3) by day on the fit part; select min mean log-loss |
| Calibration | isotonic, fit on the last 20% of each fold's training days (disjoint from the fit part); skipped if disjointness impossible |
| Entry score | E[R] = p·R_win − (1−p)·R_loss − cost_r_ex_ante; R_win/R_loss = training-day means |
| Placebo permutations | vectorized within-bucket shuffle / same-day random draw; p = (1 + #≥obs)/(n+1) |
| Trial ledger | `docs/trials.jsonl` (append-only, `intraday/trial_log.py`); DSR count = logged OOS trials (planted runs excluded) |

## Gate 0 (§2)
| Parameter | Value |
|---|---|
| Delisted source | SEC EDGAR Form 25, cross-checked vs Nasdaq Trader symbol-directory history |
| Sample | ≥ 50 tickers delisted per year 2016–2024 |
| Coverage requirement | bars near last trading date for ≥ 95%; fail ⇒ Massive flat files ($29) |
