"""Pre-registered POC parameters (mirror of docs/DECISIONS.md).

Code reads parameters from here so a run can never silently diverge from the pre-registration.
Frozen dataclass: changing a value is a code change, visible in git history.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class POCParams:
    # universe / in-play (§2, §3a)
    min_price: float = 2.0
    rvol_window: int = 14
    min_prior_sessions: int = 14  # red-team M3
    rvol_star: float = 5.0
    gap_star: float = 0.04
    rvol_min: float = 2.0
    n_max_names: int = 30

    # labeling (§3, §69-72)
    stop_atr_mult: float = 1.0
    target_r_mult: float = 2.0
    time_limit_min: int = 60
    opening_range_min: int = 5  # red-team L2
    atr_daily_lookback: int = 14
    bars_per_session: int = 78
    forced_exit_offset_min: int = 5  # T_exit = close - 5 min

    # declared label family (trials) — stop mult x time min
    stop_mult_family: tuple[float, ...] = (0.75, 1.0, 1.5)
    time_limit_family: tuple[int, ...] = (30, 60, 120)

    # fills & costs (§3, §79-88)
    latency_ms: int = 300
    entry_limit_spread_frac: float = 0.5
    fee_bps_per_side: float = 5.0
    k_impact: float = 0.1  # red-team M4: size-dependent impact
    cost_stress: tuple[float, ...] = (1.5, 2.0)

    # risk / trade sim (§3 G)
    capital: float = 10_000.0
    risk_per_trade: float = 0.005
    max_position_equity_frac: float = 0.25
    max_position_volume_frac: float = 0.01
    k_concurrent: int = 4
    theta_entry_r: float = 0.10
    pdt_max_day_trades: int = 3  # red-team F1 (margin < $25k)
    pdt_window_days: int = 5

    # statistics (§3 A-D, §4)
    n_bootstrap: int = 2000
    n_permutations: int = 1000
    wf_blocks: int = 6
    wf_embargo_days: int = 1
    cscv_partitions: int = 16  # red-team M5
    min_signal_days: int = 150
    planted_edges_r: tuple[float, ...] = (0.15, 0.25, 0.40)
    power_pass_min: float = 0.70
    power_null_max: float = 0.05

    # feature registry guard (§91, red-team L1): families NOT allowed in POC v1
    forbidden_feature_families: tuple[str, ...] = field(
        default=("event", "llm", "boomscan", "news", "edgar")
    )


PARAMS = POCParams()
