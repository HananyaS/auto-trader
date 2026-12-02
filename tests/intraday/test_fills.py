"""Quote-based fills: entry limit, stop never-better, H2 conservatism, M4 impact."""

import pytest

from intraday.fills import (
    entry_fill,
    is_conservative_entry,
    is_conservative_exit,
    market_impact_frac,
    round_trip_cost_frac,
    stop_fill,
)


def test_entry_fill_respects_limit():
    assert entry_fill(10.00, 10.02, 0.04) == 10.02  # within ask + 0.5*spread
    assert entry_fill(10.00, 10.03, 0.04) is None  # ran past the limit -> no fill


def test_stop_never_better_than_stop():
    assert stop_fill(9.50, 9.55) == 9.50  # bid above stop -> stop
    assert stop_fill(9.50, 9.20) == 9.20  # gap-through -> worse actual bid


def test_modeled_fill_conservative():
    """H2: on the quote sample, modeled fills must never beat actual for the long side."""
    pairs_entry = [(10.05, 10.04), (20.10, 20.10)]  # (modeled ask, actual ask)
    pairs_exit = [(9.95, 9.96), (19.90, 19.90)]  # (modeled bid, actual bid)
    assert all(is_conservative_entry(m, a) for m, a in pairs_entry)
    assert all(is_conservative_exit(m, a) for m, a in pairs_exit)
    assert not is_conservative_entry(10.00, 10.04)  # cheaper than reality -> flagged
    assert not is_conservative_exit(10.10, 10.04)  # richer than reality -> flagged


def test_size_impact_floor():
    """M4: at the 1%-of-volume cap, impact is non-trivial and grows with size."""
    small = market_impact_frac(0.03, 100, 1_000_000, k_impact=0.1)
    cap = market_impact_frac(0.03, 10_000, 1_000_000, k_impact=0.1)  # 1% of volume
    assert cap > small > 0
    assert cap == pytest.approx(0.1 * 0.03 * 0.1)  # k * sigma * sqrt(0.01)


def test_cost_stress_scales():
    base = round_trip_cost_frac(0.002, fee_bps=5, impact_frac=0.0003)
    assert round_trip_cost_frac(0.002, fee_bps=5, impact_frac=0.0003, stress=2.0) == pytest.approx(
        2 * base
    )
