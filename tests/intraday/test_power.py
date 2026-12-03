"""F2 (FATAL): a planted edge must propagate to the realized trade-sim P&L."""

import numpy as np
import pandas as pd

from intraday.config import POCParams
from intraday.power import plant_edge
from intraday.tradesim import simulate


def _book(n=200, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n // 4)
    rows = []
    for i in range(n):
        d = days[i // 4]
        entry = pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=35 + 15 * (i % 4))
        rows.append(
            {
                "symbol": f"S{i}",
                "day": d.date(),
                "entry_time": entry,
                "exit_time": entry + pd.Timedelta(minutes=10),
                "entry_price": 10.0,
                "stop": 9.8,
                "r": float(rng.choice([-1.0, -1.0, 0.2, 2.0])),
                "pred_edge_r": 0.3,
                "volume": 1_000_000.0,
                "flag": bool(i % 2 == 0),
            }
        )
    return pd.DataFrame(rows)


def test_planting_propagates_to_labels():
    book = _book()
    mask = book["flag"]
    before = book.loc[mask, "r"].mean()
    planted, converted = plant_edge(book, mask, 0.25)
    after = planted.loc[mask, "r"].mean()
    assert converted
    assert after - before >= 0.25
    assert after - before < 0.25 + 3.0 / mask.sum()  # overshoot bounded by one conversion
    assert (planted.loc[~mask, "r"] == book.loc[~mask, "r"]).all()  # rest untouched


def test_planting_keeps_costs_when_r_is_net():
    """R2-6: a converted trade's net R = target R minus ITS cost, never the gross target."""
    book = _book(40)
    book["r_gross"] = book["r"] + 0.3  # each trade paid 0.3R of costs
    mask = book["flag"]
    planted, converted = plant_edge(book, mask, 0.25)
    assert converted
    conv = planted.loc[converted]
    assert (conv["r_gross"] == 2.0).all()
    assert np.allclose(conv["r"], 2.0 - 0.3)
    assert planted.loc[mask, "r"].mean() - book.loc[mask, "r"].mean() >= 0.25


def test_absolute_mode_reaches_net_target():
    """R2-8: absolute planting lifts the subset's NET mean to ~edge, regardless of baseline."""
    book = _book(400)
    book["r_gross"] = book["r"] + 0.3
    book["r"] = book["r"] - 0.3  # heavy cost burden -> negative net baseline
    mask = book["flag"]
    assert book.loc[mask, "r"].mean() < 0
    planted, conv = plant_edge(book, mask, 0.25, mode="absolute")
    m = planted.loc[mask, "r"].mean()
    assert conv and 0.25 <= m < 0.25 + 3.0 / mask.sum()
    # already above target -> nothing to do
    again, conv2 = plant_edge(planted, mask, 0.10, mode="absolute")
    assert conv2 == [] and (again["r"] == planted["r"]).all()


def test_unknown_plant_mode_rejected():
    import pytest

    book = _book(12)
    with pytest.raises(ValueError):
        plant_edge(book, book["flag"], 0.1, mode="bogus")


def test_planting_propagates_to_pnl():
    """The trade sim (what the PASS rule reads) must see the planted edge in P&L."""
    no_pdt = POCParams(pdt_max_day_trades=10_000)
    book = _book()
    base = simulate(book, no_pdt)
    planted, _ = plant_edge(book, book["flag"], 0.25)
    boosted = simulate(planted, no_pdt)
    assert boosted.executed == base.executed
    assert boosted.daily_returns.sum() > base.daily_returns.sum()
