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
    mode: str = "increment",
    seed: int = 0,
) -> tuple[pd.DataFrame, list[int]]:
    """Plant an edge on the masked subset by converting losers/neutrals to target outcomes.

    mode="increment": raise the subset's mean realized R by ~``edge_r``.
    mode="absolute":  raise it until the subset's mean NET R is ~``edge_r`` (red-team R2-8: the
                      §3 D power check plants absolute net edges, because PASS tests absolute
                      top-decile R after costs > 0).
    Returns (modified_copy, converted_row_labels).
    """
    if mode not in ("increment", "absolute"):
        raise ValueError("mode must be 'increment' or 'absolute'")
    out = trades.copy()
    subset = out[subset_mask]
    n = len(subset)
    if n == 0:
        return out, []
    if mode == "increment":
        needed = edge_r * n  # total R to add across the subset
    else:
        needed = (edge_r - float(subset["r"].mean())) * n
        if needed <= 0:
            return out, []
    gross_col = "r_gross" if "r_gross" in subset.columns else "r"
    eligible = subset[subset[gross_col] < target_r]
    rng = np.random.default_rng(seed)
    order = rng.permutation(eligible.index.to_numpy())

    # Red-team R2-6: when ``r`` is net of costs, a converted trade keeps its own cost — set the
    # GROSS outcome to the target and subtract the trade's cost, never paste a gross R into ``r``.
    net = "r_gross" in out.columns
    added, converted = 0.0, []
    for idx in order:
        if added >= needed:
            break
        cost_r = float(out.at[idx, "r_gross"] - out.at[idx, "r"]) if net else 0.0
        new_r = target_r - cost_r
        gain = new_r - out.at[idx, "r"]
        if gain <= 0:
            continue
        out.at[idx, "r"] = new_r
        if net:
            out.at[idx, "r_gross"] = target_r
        if "exit_reason" in out.columns:
            out.at[idx, "exit_reason"] = "target"
        added += gain
        converted.append(int(idx))
    return out, converted
