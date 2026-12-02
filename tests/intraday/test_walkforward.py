"""§3 B walk-forward: expanding, 6 sequential OOS blocks, embargo; §113 sealed holdout."""

import pytest

from intraday.walkforward import expanding_blocks, split_holdout


def test_six_sequential_blocks_with_embargo():
    days = list(range(70))
    folds = expanding_blocks(days, n_blocks=6, embargo_days=1)
    assert [f.k for f in folds] == [1, 2, 3, 4, 5, 6]
    tests = [d for f in folds for d in f.test_days]
    assert tests == sorted(tests) and len(tests) == len(set(tests))  # contiguous, disjoint
    for f in folds:
        assert max(f.train_days) < min(f.test_days)  # train strictly earlier
        assert min(f.test_days) - max(f.train_days) == 2  # exactly 1 embargo day skipped
    assert len(folds[-1].train_days) > len(folds[0].train_days)  # expanding


def test_too_few_days_raises():
    with pytest.raises(ValueError):
        expanding_blocks(list(range(5)), n_blocks=6)


def test_holdout_is_most_recent_and_disjoint():
    research, hold = split_holdout(list(range(300)), holdout_days=252)
    assert hold == list(range(48, 300)) and research == list(range(48))
    assert not set(research) & set(hold)
