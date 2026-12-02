"""Quote-based fills + cost model (§79-88, red-team H2/M4).

Entry at the ask after latency (buyer), exits at the bid (seller); stops never fill better than
the stop; a size-dependent market-impact term is added on top of spread+fees. Helpers let the
validation test assert the modeled fills are never better than actual quote fills for the long
side (conservative).
"""

from __future__ import annotations

import numpy as np

BPS = 1e-4


def entry_fill(decision_ask: float, ask_after_latency: float, spread: float, *, limit_frac=0.5):
    """Marketable-limit entry. Returns fill price, or None if the ask ran past the limit.

    limit = decision_ask + limit_frac * spread (spec §80).
    """
    limit = decision_ask + limit_frac * spread
    return ask_after_latency if ask_after_latency <= limit else None


def stop_fill(stop: float, bid_at_touch: float) -> float:
    """Stop exit never better than the stop; gap-throughs fill at the (worse) actual bid."""
    return min(stop, bid_at_touch)


def market_impact_frac(sigma: float, qty: float, volume: float, *, k_impact: float) -> float:
    """Size-dependent impact as a fraction of price: k * sigma * sqrt(Q / V) (red-team M4)."""
    if volume <= 0:
        return 0.0
    return float(k_impact * sigma * np.sqrt(max(qty, 0.0) / volume))


def round_trip_cost_frac(
    spread_frac: float, *, fee_bps: float, impact_frac: float = 0.0, stress: float = 1.0
) -> float:
    """Total round-trip cost as a fraction of price (both sides), with a stress multiplier."""
    spread_cost = spread_frac  # cross half-spread each side -> ~full spread round trip
    fees = 2 * fee_bps * BPS
    return float(stress * (spread_cost + fees + 2 * impact_frac))


def is_conservative_entry(modeled_ask: float, actual_ask: float) -> bool:
    """Buyer: modeled entry must be >= actual (never cheaper than reality)."""
    return modeled_ask >= actual_ask - 1e-12


def is_conservative_exit(modeled_bid: float, actual_bid: float) -> bool:
    """Seller: modeled exit must be <= actual (never richer than reality)."""
    return modeled_bid <= actual_bid + 1e-12
