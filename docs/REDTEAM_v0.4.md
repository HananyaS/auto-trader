# Red-team review — Intraday Stocks-in-Play POC spec v0.4

Reviewer stance: skeptical small-cap intraday quant. Goal: find what makes a backtest edge
fake, or makes a real edge die on a weak test. Rounds 1–2 fixes (v0.2–v0.4) already closed
many issues; below are the **surviving** findings after a skeptic-refutation pass. Every finding
has a runnable test in `tests/intraday/` (synthetic data, no network).

| ID | Sev | Location | Finding | Test (file) | Status |
|---|---|---|---|---|---|
| F1 | FATAL | §3 G, §112, §127 | $10K ⇒ every trade is a day-trade; trade-sim must enforce PDT ≤3/5-day or the PASS is untradeable | `test_tradesim.py::test_pdt_cap_enforced` | fixed in `tradesim.py` |
| F2 | FATAL | §3 D, §103–104 | planted edge must propagate to realized trade-sim P&L, not only labels | `test_power.py::test_planting_propagates_to_pnl` | fixed in `power.py` |
| H1 | HIGH | §70–72 | daily ATR(14) must exclude the current in-play day (else look-ahead in the vol scale) | `test_volatility.py::test_atr_source_is_causal` | fixed in `volatility.py` |
| H2 | HIGH | §82–84 | minute-bar barrier detection can't sequence intrabar; bound same-bar rate + prove conservative | `test_labeling.py::test_same_bar_both_barriers_rate`, `test_fills.py::test_modeled_fill_conservative` | fixed in `labeling.py`/`fills.py` |
| H3 | HIGH | §4, §74, §144 | DSR trial count must include every OOS trial family | `test_stats.py::test_deflated_sharpe_counts_trials` | fixed in `stats.py` |
| H4 | HIGH | §90, §94 | causality test at many t incl. boundaries; causal transforms only | `test_features.py::test_all_features_causal` | fixed in `features.py` |
| M1 | MED | §3 A/B | overlapping labels not uniqueness-weighted; report concurrency | `test_labeling.py::test_label_uniqueness_reported` | fixed in `labeling.py` |
| M2 | MED | §109/§143 | regime set must be unambiguous ex ante | `test_regime.py::test_each_day_one_regime` | fixed in `regime.py` + DECISIONS |
| M3 | MED | §57 | in-play undefined for <14 prior sessions | `test_universe.py::test_short_history_excluded` | fixed in `universe.py` |
| M4 | MED | §87/§127 | flat 5bps understates impact near volume cap | `test_fills.py::test_size_impact_floor` | fixed in `fills.py` |
| M5 | MED | §144 | CSCV/PBO partition count unspecified | `test_stats.py::test_pbo_detects_overfit` | fixed in `stats.py` + DECISIONS |
| L1 | LOW | §91 | POC v1 excludes event/LLM/boomscan features | `test_features.py::test_poc_v1_feature_registry` | guard test |

## Round 2 (re-review of implemented code)
| ID | Sev | Location | Finding | Test (file) | Status |
|---|---|---|---|---|---|
| R2-1 | HIGH | data convention | Alpaca bars are start-stamped UTC; using them as-is makes the decision bar at t also the first "monitored" bar (off-by-one look-ahead) | `test_pipeline.py::test_to_end_stamped_et`, `::test_bar_at_decision_time_is_not_monitored` | fixed: end-stamped naive-ET convention + `to_end_stamped_et` |
| R2-2 | MED | §84 | target filled on `high >= target`; spec requires a print strictly through | `test_pipeline.py::test_target_requires_print_strictly_through` | fixed in `labeling.py` |
| R2-3 | MED | §4 | "deflated Sharpe > 0" is vacuous if DSR is a probability | `test_pass_rule.py::test_each_condition_can_fail` | pre-registered: DSR prob > 0.5 (SR > E[max SR]); 0.95 reported |
| R2-4 | MED | §4 | v1 STOP path underdefined (event round only reached via ESCALATE) | `test_pass_rule.py::test_escalate_vs_stop_vs_inconclusive` | pre-registered verdict logic |
| R2-5 | HIGH | §70-72, §87 | with a 5-min ATR scale, risk ≈ 0.5% of price ⇒ spread+fees ≈ **0.3R per trade**; planted +0.15/+0.25R edges are below per-trade cost | `test_pipeline.py::test_cost_in_r_reported` | `cost_r` reported per candidate; owner to judge before first run |
| R2-6 | HIGH | §3 D | `plant_edge` pasted gross target R into net `r`, erasing costs ⇒ overstated power | `test_power.py::test_planting_keeps_costs_when_r_is_net` | fixed in `power.py` |
| R2-7 | MED | §3 Fills | gap-through stops filled at the stop on bars | `test_pipeline.py::test_gap_through_stop_fills_at_worse_open` | fixed: fill at min(stop, bar open) |
| R2-8 | HIGH | §3 D | "rule's true edge is +X R" is ambiguous (increment vs absolute). With baseline net ≈ −0.3R (R2-5), incremental planting can never satisfy "top decile > 0 after costs" ⇒ P(PASS\|+0.25R) ≈ 0 at any N ⇒ POC unreadable | `test_power.py::test_absolute_mode_reaches_net_target` | pre-registered: **absolute net** edge on the rule subset |
| R2-9 | HIGH | §3 G | trade-sim allocation of the scarce PDT budget (3 day-trades / 5 sessions) is unspecified; earliest-first spends it on marginal signals. Smoke run at +0.40R: 148 executed vs 342 PDT-dropped; "survives 2× costs" failed | power harness `dropped_pdt` column | **OPEN — owner decision** (raise θ ex ante to budget, cash account, or ≥$25k) |
| R2-10 | MED | §4 | PBO config family undefined; with θ-variants as configs PBO ≈ 0.44 even for a strong planted edge | power harness `pbo` | pre-registered: PBO over the declared 9-config label family; harness θ-proxy reported separately |
| R2-11 | HIGH | §3 D, §4 | Synthetic power run (1,500 days): every statistical test detects +0.25R at ~100%, but "survives 2× costs" passes only 10% because +0.25R − 0.3R cost < 0. P(PASS\|+0.25R)=0.05 at any N. The spec's relaxation order (holdout → years) relaxes conditions that don't bind | `docs/results/POWER_SYNTHETIC.md` | **OPEN — owner decision** (lower cost/R, make 2× a sensitivity, or restate the target edge) |
| R2-12 | MED | §3 D | 20 null replicates can't certify P(PASS\|null) ≤ 5% (0/20 ⇒ 95% UB ≈ 0.14); need ≥ 60 | rule of three | run ≥ 60 null reps in the power pre-check |
| R2-13 | MED | §3 Fills, §83 | the pull plan has no trade prints, so the quote path cannot trigger stops on "first trade ≤ stop" / targets on "trade > target" | `test_pipeline_gaps.py::test_quote_trades_path_overrides_proxy` | quote path uses the **bid as the proxy** (bid ≤ stop ⇒ stop, fill min(stop, bid); bid > target ⇒ target at target). Uses trade prints if supplied. More conservative on stops than prints, so H2 remains a one-sided check |
| R2-14 | HIGH | §3 A-C, §4 | the meta-label score subtracts ex-ante cost, so on **net** R the decile spread, slope and both placebos can pass on a NULL market by ranking cheap trades first. Also, "pre-cost" sorts on `r_gross` still paid the entry half-spread, and 16 features were tested at α = 0.05 with no multiplicity correction (≈ 55% chance of a false "monotonic feature" ⇒ spurious ESCALATE) | null run `results/run_synthetic_20261206T161624Z`: net spread/slope/placebos pass (p=0.001), mid-to-mid all null (p=0.30); `test_pipeline_gaps.py::test_context_features_and_precost`, `::test_sort_report_alpha_widens_ci` | pre-cost sorts use **mid-to-mid `r_precost`**, a **Bonferroni** α/n_features, and "monotonic" = spread AND slope CIs exclude 0 with the same sign. Every run reports a **cost-sorting diagnostic** (top/spread/slope/placebo on `r_precost`). The §4 gate is unchanged: top-decile **net** CI > 0 still binds. **Owner decision (2026-12-06): §4 placebos now run on `r_precost`** (`placebos.placebo_ps`; test `test_placebos.py::test_precost_placebos_not_fooled_by_cost_sorting`) |
| R2-15 | MED | §2, §109 | VIX is not on Alpaca; there are no prior full-day bars for an RVOL-by-TOD profile; and a 20%-of-all-non-in-play control sample dominates the pull budget (≈ 600 name-days/day) | `alpaca_source.py` docstring | VIX regime ⇒ **SPY 20-day realized vol (×√252×100) as of D−1** (terciles are rank-based, so a proxy only needs the same ordering). `rvol_tod` is NaN on the Alpaca path (RVOL5 carries relative volume). Control kept at 20% as specified; budget it as a long nightly pull, cached and resumable |

## Resolutions folded into DECISIONS.md
- Opening-range window = **5 min** (L2). Daily ATR(14) = sessions **≤ D−1** (H1).
- In-play requires **≥14 prior sessions**, else excluded (M3).
- Regimes = **prior-day VIX tercile only (3 regimes)**; IWM-trend kept as a reported secondary
  split, not part of the "≥2 of 3 regimes" PASS gate (M2).
- CSCV partitions **S = 16** (M5). Market-impact stress term `k·σ·√(Q/V)` added on top of the
  1.5×/2× cost stress (M4).

## Residual risks (accepted, logged)
- L3: no displayed-size / L2 depth data → capacity capped only by 1% of 5-min volume.
- Minute-bar barrier resolution (H2) is validated conservative on the quote sample, but the
  bulk path remains bar-resolution; the same-bar-both-barriers rate is a monitored diagnostic.
