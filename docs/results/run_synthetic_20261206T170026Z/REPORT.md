# Intraday POC run `synthetic_20261206T170026Z`

- Source: **synthetic** (null market, 40 symbols)
- Span: 2022-01-03 → 2024-12-31; research days 501, sealed holdout 252 (opened once)
- Wall time: 9.9 min

## Verdict: **POWER_NOT_MET**

Conditions are informational unless verdict is PASS/ESCALATE/STOP; POWER_NOT_MET means results may not be read (§3 D).

Power inputs (from the §3 D pre-check): P(PASS | +0.25R) = 0.05, P(PASS | null) = 0.0.

## §4 conditions (informational unless the verdict is PASS/ESCALATE/STOP)

| condition | ok |
|---|---|
| top_decile_ci_lo>0 | ❌ |
| spread_ci_lo>0 | ✅ |
| slope_ci_lo>0 | ✅ |
| beats_placebo_shuffle | ❌ |
| beats_placebo_random | ❌ |
| beats_control_top_decile | ❌ |
| tradesim_ci_lo>0 | ❌ |
| tradesim_survives_2x_costs | ❌ |
| years_positive>=70% | ❌ |
| regimes>=2of3 | ❌ |
| dsr>0 (prob>0.5) | ❌ |
| pbo<0.2 | ❌ |
| holdout_mean>=0 | ❌ |
| holdout_not_below_oos | ✅ |
| label_family_same_sign | ✅ |

## Data

- In-play name-days: 2044; primary-config candidates 132212; all 9 configs 1122726; control candidates 232876
- Median cost per trade: 0.156 R
- Effective N (day clustering): n=112452, deff=6.61, n_eff=17017

## Model / sorts (OOS walk-forward, primary config s1_t60)

- Top decile net R CI: lo=-0.175; spread CI lo=+0.361; slope CI lo=+0.036
- Placebos (§4, on mid-to-mid R per R2-14): shuffle p=0.303, random-entry p=0.123; beats control: False
- Net-R placebos (diagnostic only; cost sorting inflates them): shuffle p=0.001, random-entry p=0.001
- Model score on mid-to-mid R: top [-0.066, +0.042], spread [-0.063, +0.073], slope [-0.003, +0.008]
- Decile means (net R): -0.558, -0.376, -0.326, -0.227, -0.219, -0.168, -0.150, -0.121, -0.138, -0.122

## Trade sim (PDT ≤ 3 day-trades / 5 sessions, θ = 0.10R)

- Executed 26, dropped by PDT 253; mean daily return -0.00013, daily Sharpe -0.139
- CI lo -0.00022; survives 2× costs: False
- Years positive 0%; regimes with CI lo > 0: 0/3
- DSR prob 0.000 (trials=29); PBO over 9 label configs 0.293; label family same sign: True
- Holdout mean daily return -0.00007 (p below OOS 0.635)

## Label family (mean net R of the selected trades under each config)

| config | mean R |
|---|---|
| s0.75_t30 | -0.392 |
| s0.75_t60 | -0.452 |
| s0.75_t120 | -0.457 |
| s1_t30 | -0.348 |
| s1_t60 | -0.453 |
| s1_t120 | -0.485 |
| s1.5_t30 | -0.219 |
| s1.5_t60 | -0.346 |
| s1.5_t120 | -0.364 |

## Bar vs quote fill path (red-team H2)

- n=299, mean(bar − quote) = -0.1111 R, median -0.0183 R, bar better by >0.02R in 22%; conservative: True

## Model-free pre-cost feature sorts (Bonferroni)

| feature | spread CI | slope CI | monotonic |
|---|---|---|---|
| vwap_distance | [-0.131, +0.078] | [-0.013, +0.005] | False |
| or_high_distance | [-0.152, +0.066] | [-0.016, +0.002] | False |
| or_low_distance | [-0.141, +0.083] | [-0.014, +0.003] | False |
| ret_1 | [-0.046, +0.055] | [-0.002, +0.006] | False |
| ret_5 | [-0.069, +0.033] | [-0.005, +0.002] | False |
| ret_15 | [-0.112, +0.014] | [-0.007, +0.005] | False |
| ret_30 | [-0.123, +0.043] | [-0.009, +0.006] | False |
| ret_60 | [-0.156, +0.049] | [-0.011, +0.006] | False |
| realized_vol_15 | [-0.072, +0.099] | [-0.006, +0.011] | False |
| modwt_er_l1 | [-0.077, +0.089] | [-0.008, +0.007] | False |
| modwt_er_l3 | [-0.077, +0.091] | [-0.006, +0.009] | False |
| time_of_day | [-0.081, +0.124] | [-0.008, +0.009] | False |
| gap | [-0.153, +0.085] | [-0.012, +0.006] | False |
| quoted_spread | [-0.136, +0.107] | [-0.009, +0.010] | False |
| rvol_tod | [-0.134, +0.093] | [-0.012, +0.005] | False |
| rvol5 | [-0.140, +0.067] | [-0.013, +0.005] | False |

## Benchmarks (net R, OOS)

| benchmark | n | mean R | CI |
|---|---|---|---|
| bm_orb5 | 1511 | -0.291 | [-0.358, -0.222] |
| bm_orb15 | 1405 | -0.277 | [-0.353, -0.208] |
| bm_vwap_reclaim | 6695 | -0.266 | [-0.301, -0.230] |
