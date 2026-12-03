"""§3 B GBM meta-label walk-forward: no future leakage, detects planted signal, NaN-native."""

import numpy as np
import pandas as pd
import pytest

from intraday.gbm import GRID, walk_forward_gbm
from intraday.sorts import sort_report
from intraday.synth import feature_book
from intraday.walkforward import expanding_blocks

# speed: 2 light configs; the full pre-registered 20-config GRID is used in real runs
SMALL_GRID = [dict(g, max_iter=60) for g in GRID[:2]]
FEATS = ["x1", "x2"]


def test_grid_is_pre_registered_20():
    assert len(GRID) == 20
    assert len({tuple(sorted(g.items())) for g in GRID}) == 20


def test_no_future_leak_into_fold_predictions():
    """Changing ANY label on/after a fold's first test day must not move that fold's predictions."""
    book = feature_book(n_days=70, per_day=20, signal=1.0, seed=1)
    oos, _ = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    fold1 = expanding_blocks(book["day"], n_blocks=6, embargo_days=1)[0]
    cutoff = min(fold1.test_days)

    tampered = book.copy()
    late = tampered["day"] >= cutoff
    tampered.loc[late, "r_gross"] = -tampered.loc[late, "r_gross"]  # flip every future label
    tampered.loc[late, "r"] = tampered.loc[late, "r_gross"] - 0.1
    oos2, _ = walk_forward_gbm(tampered, FEATS, grid=SMALL_GRID)

    a = oos[oos["fold"] == 1].sort_values(["day", "x1"])["p_win"].to_numpy()
    b = oos2[oos2["fold"] == 1].sort_values(["day", "x1"])["p_win"].to_numpy()
    assert len(a) > 0
    np.testing.assert_allclose(a, b)


def test_oos_covers_six_blocks_only():
    book = feature_book(n_days=70, per_day=10, seed=2)
    oos, infos = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    assert sorted(oos["fold"].unique()) == [1, 2, 3, 4, 5, 6]
    first_test = min(expanding_blocks(book["day"])[0].test_days)
    assert oos["day"].min() == first_test  # initial train chunk never scored
    assert all(i.n_train > 0 for i in infos)
    assert all(infos[j].n_train <= infos[j + 1].n_train for j in range(len(infos) - 1))


def test_detects_planted_signal():
    book = feature_book(n_days=140, per_day=30, signal=1.2, seed=3)
    oos, _ = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    rep = sort_report(oos, "pred_edge_r", n_boot=400)
    assert rep["spread_ci"][0] > 0
    assert np.corrcoef(oos["p_win"], oos["x1"])[0, 1] > 0.5


def test_null_signal_not_detected():
    book = feature_book(n_days=140, per_day=30, signal=0.0, seed=4)
    oos, _ = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    lo, hi = sort_report(oos, "pred_edge_r", n_boot=400)["spread_ci"]
    assert lo < 0.25  # no robust skill on pure noise
    assert abs(np.corrcoef(oos["p_win"].rank(), oos["r"].rank())[0, 1]) < 0.1


def test_nan_features_supported():
    book = feature_book(n_days=70, per_day=10, nan_frac=0.3, seed=5)
    oos, _ = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    assert oos["p_win"].between(0, 1).all()


def test_expected_r_uses_ex_ante_cost():
    book = feature_book(n_days=70, per_day=10, signal=1.0, seed=6)
    oos, infos = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    f1 = oos[oos["fold"] == 1]
    info = next(i for i in infos if i.k == 1)
    expected = f1["p_win"] * info.r_win - (1 - f1["p_win"]) * info.r_loss - f1["cost_r_ex_ante"]
    np.testing.assert_allclose(f1["pred_edge_r"], expected)


def test_empty_feature_list_rejected():
    with pytest.raises(ValueError, match="feature_cols"):
        walk_forward_gbm(feature_book(n_days=30, per_day=5), [], grid=SMALL_GRID)


def test_isotonic_calibration_bounded_and_monotone():
    book = feature_book(n_days=140, per_day=30, signal=1.0, seed=7)
    oos, _ = walk_forward_gbm(book, FEATS, grid=SMALL_GRID)
    # calibrated probabilities within [0,1] and reasonably calibrated in aggregate
    assert oos["p_win"].between(0, 1).all()
    assert abs(oos["p_win"].mean() - (oos["r_gross"] > 0).mean()) < 0.06
    by = pd.qcut(oos["p_win"].rank(method="first"), 5, labels=False)
    win_by_bin = (oos["r_gross"] > 0).groupby(by).mean()
    assert win_by_bin.iloc[-1] > win_by_bin.iloc[0]
