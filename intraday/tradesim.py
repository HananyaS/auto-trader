"""Trade simulation with PDT enforcement (§3 G; red-team F1).

Every intraday trade opens and closes the same session, so under a margin account < $25k it is a
*day trade*: the sim enforces <= pdt_max_day_trades per rolling pdt_window_days sessions. Without
this cap the trade-sim PASS would be untradeable at $10k. Positions are opened/closed in event
time so K-concurrency and one-per-symbol are genuinely enforced. Consumes the realized ``r`` per
trade, so planted edges propagate through P&L (red-team F2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from intraday.config import PARAMS, POCParams


@dataclass(frozen=True)
class SimResult:
    executed: int
    dropped_pdt: int
    dropped_theta: int
    dropped_concurrent: int
    final_equity: float
    daily_returns: pd.Series
    max_daytrades_in_window: int  # max day-trades found in any rolling window (<= pdt cap)


def simulate(trades: pd.DataFrame, params: POCParams = PARAMS) -> SimResult:
    """Sequential long-only sim. ``trades`` columns: symbol, day, entry_time, exit_time,
    entry_price, stop, r (realized R), pred_edge_r, volume.
    """
    t = trades.sort_values("entry_time").reset_index(drop=True)
    sessions = sorted(t["day"].unique())
    pos_of = {d: i for i, d in enumerate(sessions)}

    equity = params.capital
    daily_pnl: dict[object, float] = dict.fromkeys(sessions, 0.0)
    open_positions: list[dict] = []  # {symbol, exit_time, pnl, day}
    daytrade_days: list[int] = []
    executed = dropped_pdt = dropped_theta = dropped_conc = 0

    def close_due(now: pd.Timestamp) -> None:
        nonlocal open_positions
        still = []
        for p in open_positions:
            if p["exit_time"] <= now:
                daily_pnl[p["day"]] += p["pnl"]
            else:
                still.append(p)
        open_positions = still

    for _, row in t.iterrows():
        close_due(row["entry_time"])
        if row["pred_edge_r"] < params.theta_entry_r:
            dropped_theta += 1
            continue
        if any(p["symbol"] == row["symbol"] for p in open_positions):
            continue
        if len(open_positions) >= params.k_concurrent:
            dropped_conc += 1
            continue
        p = pos_of[row["day"]]
        recent = sum(1 for d in daytrade_days if p - params.pdt_window_days < d <= p)
        if recent >= params.pdt_max_day_trades:
            dropped_pdt += 1
            continue

        risk_ps = row["entry_price"] - row["stop"]
        if risk_ps <= 0:
            continue
        qty = (params.risk_per_trade * equity) / risk_ps
        qty = min(qty, params.max_position_equity_frac * equity / row["entry_price"])
        qty = min(qty, params.max_position_volume_frac * row["volume"])
        qty = math.floor(qty)
        if qty < 1:
            continue

        open_positions.append(
            {"symbol": row["symbol"], "exit_time": row["exit_time"],
             "pnl": qty * risk_ps * row["r"], "day": row["day"]}
        )
        daytrade_days.append(p)
        executed += 1

    for p in open_positions:  # close any still open at end
        daily_pnl[p["day"]] += p["pnl"]

    # rolling-window day-trade audit
    max_in_window = 0
    for i in range(len(sessions)):
        cnt = sum(1 for d in daytrade_days if i - params.pdt_window_days < d <= i)
        max_in_window = max(max_in_window, cnt)

    eq = params.capital
    rets = {}
    for d in sessions:
        rets[d] = daily_pnl[d] / eq if eq else 0.0
        eq += daily_pnl[d]
    return SimResult(
        executed, dropped_pdt, dropped_theta, dropped_conc, eq,
        pd.Series(rets).sort_index(), max_in_window,
    )
