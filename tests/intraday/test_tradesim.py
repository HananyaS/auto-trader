"""F1 (FATAL): the $10K trade sim must enforce PDT; plus K-concurrency and theta."""

import pandas as pd

from intraday.config import POCParams
from intraday.tradesim import simulate


def _trades(n, *, day="2021-01-04", minutes_apart=10, hold=5, edge=0.3, r=0.5, overlap=False):
    base = pd.Timestamp(f"{day} 09:35")
    rows = []
    for i in range(n):
        entry = base + pd.Timedelta(minutes=(0 if overlap else i * minutes_apart))
        rows.append(
            {
                "symbol": f"S{i}",
                "day": pd.Timestamp(day).date(),
                "entry_time": entry,
                "exit_time": entry + pd.Timedelta(minutes=hold),
                "entry_price": 10.0,
                "stop": 9.8,
                "r": r,
                "pred_edge_r": edge,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows)


def test_pdt_cap_enforced():
    res = simulate(_trades(6))
    assert res.executed == 3
    assert res.dropped_pdt == 3
    assert res.max_daytrades_in_window <= 3


def test_pdt_window_rolls_over():
    days = pd.bdate_range("2021-01-04", periods=7)
    frames = [_trades(2, day=str(d.date())) for d in days]
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = [f"S{i}" for i in range(len(df))]
    res = simulate(df)
    assert res.max_daytrades_in_window <= 3
    assert res.executed > 3  # window rolls: trading resumes after 5 sessions


def test_pdt_unlimited_account_not_capped():
    rich = POCParams(pdt_max_day_trades=10_000)
    assert simulate(_trades(6), rich).executed == 6


def test_k_concurrency_enforced():
    big = POCParams(pdt_max_day_trades=10_000)
    res = simulate(_trades(6, overlap=True, hold=60), big)
    assert res.executed == big.k_concurrent
    assert res.dropped_concurrent == 6 - big.k_concurrent


def test_theta_filter():
    res = simulate(_trades(4, edge=0.05))
    assert res.executed == 0 and res.dropped_theta == 4
