"""Planted-signal power injection (§3 D; red-team F2).

Plants a known edge by moving a fraction of non-target outcomes on a feature-defined subset to
the target outcome, setting the *realized* R (``r``) — not a separate label — so the edge
propagates through the trade-sim P&L, which is what the trade-sim PASS condition is judged on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def plant_edge(
    trades: pd.DataFrame,
    subset_mask: pd.Series,
    edge_r: float,
    *,
    target_r: float = 2.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[int]]:
    """Raise the mean realized R of the masked subset by ~``edge_r`` by converting losers/neutrals
    to target outcomes. Returns (modified_copy, converted_row_labels).
    """
    out = trades.copy()
    subset = out[subset_mask]
    n = len(subset)
    if n == 0:
        return out, []
    needed = edge_r * n  # total R to add across the subset
    eligible = subset[subset["r"] < target_r]
    rng = np.random.default_rng(seed)
    order = rng.permutation(eligible.index.to_numpy())

    added, converted = 0.0, []
    for idx in order:
        if added >= needed:
            break
        gain = target_r - out.at[idx, "r"]
        out.at[idx, "r"] = target_r
        if "exit_reason" in out.columns:
            out.at[idx, "exit_reason"] = "target"
        added += gain
        converted.append(int(idx))
    return out, converted
