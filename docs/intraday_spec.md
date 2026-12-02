# Intraday Stocks-in-Play System — Plan & POC Spec (v0.4)

Owner: Shachar · Repo: antrader (HananyaS/antrader) · Status: pre-POC
Capital: ~$10K, long-only, US equities, Alpaca broker. Operator in Israel (US RTH = 16:30–23:00 IL).
Changelog v0.2: red-team round 1 fixes (quote-based fills, exit rules, non-overlapping trade sim, power-checked
monotonicity rule, delisted gate, ATR source, walk-forward definition, boomscan deferred, data-pull plan,
planted-signal method, live-engineering gate, PASS clarifications).
Changelog v0.3: red-team round 2 — quote pulls limited to a calibration sample + evaluation trades (full pulls
infeasible), modeled-spread validation incl. stop-event tails, slope CI wording, PDT rules in trade sim.
Changelog v0.4: power of the full PASS rule (not just each test), holdout criterion, pre-registered parameter
table (§3a), session/forced-exit and calendar rules, delisted-list source, missing-history features as NaN.

## 0. Goal and decision framing
Determine — cheaply and with measured statistical power — whether intraday returns of US "stocks in play"
contain exploitable, cost-surviving structure that a model can rank. Only if yes, build the live system.
The POC is setup-agnostic: it does not hinge on one rule (e.g. ORB) surviving. All labels, fills and
evaluation are long-only.

## 1. Architecture (target, post-POC)
Live plane (deterministic daemon, no LLM in order path):
1. Universe builder (premarket): boomscan score (daily model, 1–5d horizon), premarket gap, RVOL, float,
   fresh 8-K / offering filings (S-1/S-3/424B), LLM-tagged catalysts → 50–150 names with priors.
2. Stream listener: websocket trades+quotes for watchlist only (+ EDGAR, news). Append-only event log with
   exchange ts + receive ts (first-seen).
3. Signal engine: high-recall primary candidates → meta-label GBM on triple-barrier labels; features =
   price/quote (VWAP distance, OR stats, RVOL-by-time-of-day, spread, imbalance, multi-horizon returns,
   causal multi-scale/spectral features) + event (catalyst type, dilution risk, short interest, options activity).
   Enter if p·R_win − (1−p)·R_loss − costs > θ.
4. Risk gate (separate process, veto): per-trade R, daily loss, max concurrent, sector cap, spread/liquidity,
   LULD halts, stale-data kill switch, broker reconciliation every N s.
5. Execution: marketable limits; broker-side brackets; fills logged with slippage vs decision price.
Research plane: Parquet data lake (point-in-time, incl. delisted; events with as-of times) → vectorbt sweeps →
Nautilus event-driven backtests (same code as live) → promotion gates → versioned model artifact loaded at startup.
Claude supervisor: premarket brief/catalyst tags, intraday anomaly explanation, post-close drift report. Off hot path.
Infra: US-East VPS, Python + Nautilus, DuckDB/Polars, Postgres for ops state, Grafana alerts.

Live-engineering gate (must be specified and chaos-tested before rollout stage 3):
- Idempotent order submission via deterministic client_order_id; restart after submit-before-ack must not duplicate.
- Kill-switch semantics: stale data > 5 s on a held name or > 30 s feed-wide → block new entries; daily-loss
  breach → block entries and flatten via marketable limits.
- Reconciliation mismatch (positions/orders vs broker) → block entries, alert, broker state is source of truth.
- Halts / disconnect: brackets assumed inactive during halts; on reconnect, re-sync orders before any action.

## 2. POC data
- Source: Alpaca free plan historical SIP minute bars AND SIP quotes (data older than 15 min is full SIP), 2016→present.
- Gate 0 (before any analysis): build the delisted list from SEC EDGAR Form 25 filings (removal from listing),
  cross-checked with Nasdaq Trader symbol-directory history; pull ≥ 50 tickers delisted in each year 2016–2024;
  require bars returned near their last trading date for ≥ 95%. Fail → Massive Starter flat files ($29) for the POC.
- Pull plan (bars): first-5-minute bars for all symbols on all days (in-play detection + 14-day baselines),
  full-day bars only for in-play name-days and the control sample (~12k requests ≈ 1 h at 200/min, vs ~57 h
  for all-symbol minute bars).
- Pull plan (quotes): full-day quotes for every in-play name-day would take ~0.7M–14M requests (2–50 days at
  200/min), so quotes are pulled only for (a) a stratified calibration sample of ~2,000 in-play name-days
  (by price bucket, time-of-day, RVOL, year; ~100k requests ≈ 8 h) and (b) the trades in the trade simulation's
  OOS evaluation set and the sealed holdout. No quotes for the control sample.
- Universe per day: Nasdaq/NYSE common stock; price ≥ $2 (unadjusted, prior close); in-play =
  RVOL5 = first-5-min volume / mean first-5-min volume over prior 14 sessions; in-play if RVOL5 ≥ R*, or
  (|gap| ≥ G* and RVOL5 ≥ R_min); keep the top N_max by RVOL5 per day. Values in §3a.
- Control sample: random 20% of not-in-play name-days with price ≥ $2 and ADV ≥ $1M.
- Corporate actions: Alpaca/Massive splits + ticker changes → permanent ID mapping.

## 3. POC protocol
Direction: long-only throughout.
Session rules: NYSE calendar from `exchange_calendars` (holidays skipped, half-days detected). Forced exit
   T_exit = close − 5 min (15:55 ET; 12:55 ET on half-days); every barrier is truncated at T_exit, exiting at
   the bid.
Candidates: every 5-minute bar close from 09:35 ET up to min(15:00, T_exit − time limit) on in-play name-days,
   so no label ever runs past the forced exit (per label config).
Labels: triple-barrier, fixed ex ante (primary config): stop = 1×ATR, target = 2R, time limit = 60 min.
   ATR source: the in-play day's own volatility — max(opening-range high−low, 0.5 × daily ATR(14) / √78), where √78 converts a daily range to a 5-min
   bar (78 bars per regular session; use the half-day bar count on half-days);
   never 5-min bars from prior sessions.
   Declared family: stop ∈ {0.75, 1, 1.5}×ATR × time ∈ {30, 60, 120} min (9 configs), all reported and counted
   as trials; PASS is judged on the primary config only, the others must have the same sign.
Fills (quote-based): candidates use a modeled ask/bid from a spread model calibrated on the quote sample
   (price bucket, time-of-day, RVOL, year), with a separate tail model for spreads at stop triggers and
   gap-throughs; evaluation-set and holdout trades use actual SIP quotes. Validation test: on held-out sample
   name-days, median |modeled − actual fill| < 25% of spread, bias conservative (modeled never better for the
   long side on average), and 95th-percentile error at stop events conservative. Fill rules:
   - Entry: ask at decision time + 300 ms latency; no fill if ask > limit (decision ask + 0.5 × spread).
   - Stop: on first trade ≤ stop, fill at bid at that time, i.e. never better than the stop (min(stop, bid)).
     Gap-through fills at actual bid.
   - Same bar touches stop and target → treat as stop.
   - Target: limit fills only if a trade prints strictly through the target.
   - Time exit: bid at time limit.
   - Halts (LULD): no entries during halt; open positions exit at first bid after reopen.
Costs: quote-based spread is paid via the fills; add fees/slippage of 5 bps per side; stress 1.5× and 2× total
   cost (spread + fees).
Features (causal only): VWAP distance, OR high/low distance, RVOL by time of day, returns over 1/5/15/30/60 min,
   realized vol, time of day, gap, quoted spread, trailing MODWT energy ratios.
   boomscan prior is excluded from POC v1; it is added later as an ablation once walk-forward OOS scores exist.
   Features whose lookback is not yet available on the in-play day (e.g. 60-min return at 09:35) are NaN —
   never filled from the prior session; the GBM handles NaN natively.
   Causality test: each feature recomputed at t with all data after t deleted must equal its full-series value.
Analyses:
 A. Model-free sorts: per feature, quintiles → mean forward R OOS, day-clustered bootstrap CIs.
 B. GBM meta-label model: expanding-window walk-forward with 6 sequential test blocks (train only on earlier days),
    1-day embargo; inner tuning (on training data only) over a fixed 20-config grid; isotonic calibration inside
    training data.
 C. Placebos: (i) labels shuffled within day × time-of-day bucket; (ii) random entries on same name-days with the
    same exit rules.
 D. Power: planted-signal injection — on candidates meeting a fixed feature rule, convert a fraction of stop/time
    outcomes to target outcomes so the rule's true edge is +0.15R, +0.25R, +0.40R; run the full pipeline
    (fills included); report detection rate per size for each test AND for the full PASS rule in §4:
    P(PASS | planted +0.25R). Requirement before real results are looked at: P(PASS | +0.25R) ≥ 70% and
    P(PASS | no planted edge) ≤ 5%. If below 70%, relax the pre-registered weakest condition (holdout first,
    then year rule), log the change, and rerun the planted runs only — never after seeing real results.
 E. Benchmarks: ORB (5/15 min) and VWAP-reclaim rules on same days.
 F. Robustness: ±20–30% parameter perturbations; regime split (prior-day VIX tercile × IWM 20d trend).
 G. Trade simulation (tradeable P&L): from model scores, at most 1 open position per symbol and ≤ K concurrent
    positions, $10K capital, fixed fractional risk, and the broker's current day-trade (PDT) rules for that
    account size; produces daily returns used for Sharpe/DSR/PBO.
Holdout: most recent 12 months sealed (separate encrypted file), opened once.
All trials logged in RESEARCH_LOG.md; DECISIONS.md holds pre-registered thresholds before any run.

## 3a. Pre-registered parameters (proposed defaults — owner confirms in DECISIONS.md before any run)
| Parameter | Proposed value | Note |
|---|---|---|
| R* (RVOL5, in-play on volume alone) | 5 | |
| G* (abs gap) / R_min | 4% / 2 | gap names still need some volume |
| N_max in-play names per day | 30 (top by RVOL5) | |
| Primary label | 1×ATR stop, 2R target, 60 min | family of 9 counted as trials |
| Latency / entry limit | 300 ms / decision ask + 0.5×spread | |
| Fees + extra slippage | 5 bps per side | spread paid via fills |
| Cost stress | 1.5× and 2× | |
| K max concurrent positions | 4 | |
| Risk per trade | 0.5% of equity | size = risk / (entry − stop), capped at 25% equity and 1% of 5-min volume |
| θ entry threshold (trade sim) | predicted E[R] after costs ≥ +0.10R | |
| Quote calibration sample | 2,000 in-play name-days, stratified | |
| Bootstrap / permutations | 2,000 day-block / 1,000 | |
| Walk-forward | expanding, 6 sequential test blocks, 1-day embargo | |
| Holdout | most recent 12 months, sealed | |
| Gate 0 coverage | ≥ 95% of delisted sample | |
| Minimum independent signal days | 150 | below = inconclusive |
| Decision-rule power | P(PASS \| +0.25R) ≥ 70%; P(PASS \| null) ≤ 5% | §3 D |

## 4. Pass / escalate / stop
PASS (proceed to full research + event-data work) if all, on the primary config, long-only:
 - top-decile mean R after costs > 0 with day-clustered 95% CI lower bound > 0 in OOS blocks;
 - monotonicity: top-minus-bottom decile spread CI lower bound > 0 and day-bootstrapped slope of decile means has CI lower bound > 0;
 - beats both placebos (p < 0.05, day-block permutation) and the control-sample top decile;
 - trade simulation (G) mean daily return > 0 with CI lower bound > 0; survives 2× costs;
 - positive in ≥ 70% of calendar years of the evaluation span; lower CI > 0 in ≥ 2 of 3 regimes;
 - deflated Sharpe > 0 given logged trial count; PBO < 0.2;
 - sealed holdout: trade-sim mean daily return ≥ 0 and not significantly below the OOS mean (one-sided
   day-block bootstrap, p > 0.05).
Precondition for reading any of the above: the decision-rule power requirement in §3 D is met.
ESCALATE (add event features: EDGAR + news, for in-play name-days) if: no pass, but planted-signal power for
 +0.25R ≥ 80% and model-free sorts show any monotonic feature with CI excluding 0 before costs.
STOP if: no pass and no pre-cost structure, with power for +0.25R ≥ 80%, after the event-feature round.
Minimum data adequacy: ≥ 150 independent signal days; otherwise result is "inconclusive", not "stop".

## 5. Known bottlenecks and fixes (summary)
Signal-to-fill gap (quote-based fills + latency); LLM look-ahead (masked headlines → frozen distilled classifier,
pre/post-cutoff probe); boomscan leakage (monthly expanding-window retrain, purge+embargo; deferred from POC v1);
small-cap fill realism (ask/bid fills, halts); small effective N (day unit, design effect); event timestamps
(acceptance time, created not updated, first-seen calibration); multiple testing (trial log, DSR, PBO, sealed
holdout); regimes; corporate actions; premarket/long-only; data volume (targeted pulls).

## 6. Rollout
1. POC ($0, Alpaca SIP bars + quote sample) → 2. full research on history (event features, live capture in parallel for
calibration) → 3. replay parity + paper shadow 4 wk (kill if live E[R] leaves CI or slippage > 1.5× model;
requires the live-engineering gate in §1) → 4. live at 0.25× size, scale after gate review.
