"""GBM meta-label model with expanding walk-forward (§3 B).

Per OOS block k (from ``walkforward.expanding_blocks``):
  * training days = all days before block k minus the embargo; nothing from block k or later.
  * split training days in time: first (1 - calib_frac) -> model fit + inner tuning,
    last calib_frac -> isotonic calibration (still inside training).
  * inner tuning: fixed 20-config grid, GroupKFold by day on the fit part, min mean log-loss.
  * predict block k: calibrated p(win); expected R = p*R_win - (1-p)*R_loss - cost_ex_ante,
    with R_win/R_loss estimated on training days only.
HistGradientBoosting handles NaN natively (features with missing lookbacks stay NaN, §93).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from intraday.config import PARAMS
from intraday.walkforward import expanding_blocks

# Pre-registered inner grid: exactly 20 configs (DECISIONS.md).
GRID: list[dict] = [
    {
        "learning_rate": lr,
        "max_depth": d,
        "min_samples_leaf": leaf,
        "max_iter": 150,
        "l2_regularization": 1.0,
    }
    for lr, d, leaf in itertools.product((0.05, 0.1), (2, 3), (20, 50, 100, 200, 400))
]
assert len(GRID) == 20


@dataclass(frozen=True)
class FoldInfo:
    k: int
    n_train: int
    n_test: int
    chosen: dict
    r_win: float
    r_loss: float


def _fit(cfg: dict, x: pd.DataFrame, y: np.ndarray, seed: int) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **cfg)
    return m.fit(x, y)


def _tune(x: pd.DataFrame, y: np.ndarray, groups, grid, inner_folds: int, seed: int) -> dict:
    n_groups = len(np.unique(groups))
    if n_groups < inner_folds or len(np.unique(y)) < 2:
        return grid[0]
    gkf = GroupKFold(n_splits=inner_folds)
    best, best_loss = grid[0], np.inf
    for cfg in grid:
        losses = []
        for tr, va in gkf.split(x, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            p = _fit(cfg, x.iloc[tr], y[tr], seed).predict_proba(x.iloc[va])[:, 1]
            losses.append(log_loss(y[va], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        if losses and np.mean(losses) < best_loss:
            best, best_loss = cfg, float(np.mean(losses))
    return best


def walk_forward_gbm(
    cands: pd.DataFrame,
    feature_cols: list[str],
    *,
    n_blocks: int = PARAMS.wf_blocks,
    embargo_days: int = PARAMS.wf_embargo_days,
    inner_folds: int = 3,
    calib_frac: float = 0.2,
    grid: list[dict] | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[FoldInfo]]:
    """Return (OOS rows with p_win, pred_edge_r, fold) and per-fold info."""
    if not feature_cols:
        raise ValueError("feature_cols must be non-empty")
    grid = grid or GRID
    data = cands.reset_index(drop=True)
    y_all = (data["r_gross"] > 0).astype(int).to_numpy()
    out, infos = [], []
    for fold in expanding_blocks(data["day"], n_blocks=n_blocks, embargo_days=embargo_days):
        tr_mask = data["day"].isin(fold.train_days).to_numpy()
        te_mask = data["day"].isin(fold.test_days).to_numpy()
        if tr_mask.sum() == 0 or te_mask.sum() == 0:
            continue
        train_days = sorted(fold.train_days)
        n_cal = max(1, int(round(len(train_days) * calib_frac)))
        # calibrate only when fit and calibration days can be disjoint (never in-sample)
        can_calibrate = len(train_days) > n_cal
        fit_days = set(train_days[:-n_cal]) if can_calibrate else set(train_days)
        cal_days = set(train_days[-n_cal:]) if can_calibrate else set()
        fit_mask = tr_mask & data["day"].isin(fit_days).to_numpy()
        cal_mask = tr_mask & data["day"].isin(cal_days).to_numpy()

        x_fit, y_fit = data.loc[fit_mask, feature_cols], y_all[fit_mask]
        test = data.loc[te_mask].copy()
        train = data.loc[tr_mask]
        wins = train.loc[train["r_gross"] > 0, "r_gross"]
        losses = train.loc[train["r_gross"] <= 0, "r_gross"]
        r_win = float(wins.mean()) if len(wins) else PARAMS.target_r_mult
        r_loss = float(-losses.mean()) if len(losses) else 1.0

        if len(np.unique(y_fit)) < 2:
            p = np.full(len(test), float(y_all[tr_mask].mean()))
            chosen = {}
        else:
            fit_groups = data.loc[fit_mask, "day"].to_numpy()
            chosen = _tune(x_fit, y_fit, fit_groups, grid, inner_folds, seed)
            model = _fit(chosen, x_fit, y_fit, seed)
            p = model.predict_proba(test[feature_cols])[:, 1]
            if cal_mask.any() and len(np.unique(y_all[cal_mask])) > 1:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                cal_p = model.predict_proba(data.loc[cal_mask, feature_cols])[:, 1]
                iso.fit(cal_p, y_all[cal_mask])
                p = iso.predict(p)

        cost = (
            test["cost_r_ex_ante"].to_numpy()
            if "cost_r_ex_ante" in test.columns
            else np.full(len(test), float(train["cost_r"].mean()) if "cost_r" in train else 0.0)
        )
        test["p_win"] = p
        test["pred_edge_r"] = p * r_win - (1 - p) * r_loss - cost
        test["fold"] = fold.k
        out.append(test)
        infos.append(
            FoldInfo(fold.k, int(tr_mask.sum()), int(te_mask.sum()), chosen, r_win, r_loss)
        )
    oos = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return oos, infos
