"""Expanding-window walk-forward with embargo (§3 B).

All non-holdout days are split into (n_blocks + 1) contiguous equal chunks: chunk 0 is the initial
training span, chunks 1..n_blocks are the sequential OOS test blocks. Block k trains on every day
strictly before it, minus the last ``embargo_days`` days (pre-registered in DECISIONS.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    k: int
    train_days: list
    test_days: list


def expanding_blocks(days, *, n_blocks: int = 6, embargo_days: int = 1) -> list[Fold]:
    uniq = sorted(set(days))
    if len(uniq) < n_blocks + 1:
        raise ValueError("not enough days for the requested number of blocks")
    chunks = np.array_split(np.arange(len(uniq)), n_blocks + 1)
    folds = []
    for k in range(1, n_blocks + 1):
        start = int(chunks[k][0])
        train_end = start - embargo_days  # exclusive
        folds.append(
            Fold(
                k=k,
                train_days=uniq[: max(train_end, 0)],
                test_days=[uniq[i] for i in chunks[k]],
            )
        )
    return folds


def split_holdout(days, *, holdout_days: int) -> tuple[list, list]:
    """Seal the most recent ``holdout_days`` sessions (§113). Returns (research_days, holdout)."""
    uniq = sorted(set(days))
    if holdout_days <= 0:
        return uniq, []
    return uniq[:-holdout_days], uniq[-holdout_days:]
