"""Spread model calibration + validation (§75-78).

Fit on the stratified quote calibration sample (price bucket × time-of-day × RVOL × year), with
fallback to coarser strata. A separate tail multiplier models wider spreads at stop triggers /
gap-throughs. Uses a conservative quantile (> median) so the long side's modeled fills are not
better than reality on average.

Validation gate (must pass before any real result is read):
  * median |modeled - actual| < 25% of the actual spread,
  * bias conservative: mean(modeled - actual) >= 0,
  * 95th-percentile error at stop events conservative (modeled stop spread >= actual at p95).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRICE_EDGES = (2, 5, 10, 20, 50, np.inf)
TOD_EDGES = (0, 15, 60, 330, np.inf)  # minutes since open
RVOL_EDGES = (0, 5, 10, np.inf)


def _bucket(x: float, edges) -> int:
    return int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2))


def strata(price: float, tod_min: float, rvol5: float, year: int | None = None) -> tuple:
    rv = rvol5 if np.isfinite(rvol5) else 0.0
    return (_bucket(price, PRICE_EDGES), _bucket(tod_min, TOD_EDGES), _bucket(rv, RVOL_EDGES),
            year)


@dataclass
class SpreadModel:
    quantile: float = 0.6
    stop_tail_mult: float = 2.0  # conservative default until fit
    table: dict = field(default_factory=dict)  # strata key -> spread_frac (incl. coarse keys)
    global_value: float = 0.002

    def fit(self, sample: pd.DataFrame) -> SpreadModel:
        """``sample`` columns: price, tod_min, rvol5, year, spread_frac (and optional is_stop)."""
        s = sample.copy()
        keys = [strata(p, t, r, y) for p, t, r, y in
                zip(s["price"], s["tod_min"], s["rvol5"], s["year"], strict=True)]
        s["k_full"] = keys
        s["k_noyear"] = [k[:3] for k in keys]
        s["k_price"] = [k[:1] for k in keys]
        normal = s[~s.get("is_stop", pd.Series(False, index=s.index)).astype(bool)]
        q = self.quantile
        for col in ("k_full", "k_noyear", "k_price"):
            for k, v in normal.groupby(col)["spread_frac"].quantile(q).items():
                self.table[k] = float(v)
        self.global_value = float(normal["spread_frac"].quantile(q))
        if "is_stop" in s.columns and s["is_stop"].any():
            st = s[s["is_stop"].astype(bool)]
            base = np.array([self.predict(p, t, r, y, stop=False) for p, t, r, y in
                             zip(st["price"], st["tod_min"], st["rvol5"], st["year"], strict=True)])
            ratio = st["spread_frac"].to_numpy() / np.maximum(base, 1e-9)
            self.stop_tail_mult = float(max(1.0, np.quantile(ratio, 0.95)))
        return self

    def predict(self, price, tod_min, rvol5, year=None, *, stop: bool = False) -> float:
        k = strata(price, tod_min, rvol5, year)
        for key in (k, k[:3], k[:1]):
            if key in self.table:
                v = self.table[key]
                break
        else:
            v = self.global_value
        return float(v * (self.stop_tail_mult if stop else 1.0))

    def __call__(self, price: float, tod_min: float, rvol5: float) -> float:
        """Signature-compatible with ``pipeline.label_name_day(spread_frac_fn=...)``."""
        return self.predict(price, tod_min, rvol5)


def validate(model: SpreadModel, holdout: pd.DataFrame) -> dict:
    """Validation gate on held-out sample name-days (columns as in ``fit``)."""
    pred = np.array([model.predict(p, t, r, y, stop=bool(st)) for p, t, r, y, st in zip(
        holdout["price"], holdout["tod_min"], holdout["rvol5"], holdout["year"],
        holdout.get("is_stop", pd.Series(False, index=holdout.index)), strict=True)])
    actual = holdout["spread_frac"].to_numpy()
    err = pred - actual
    rel = np.abs(err) / np.maximum(actual, 1e-9)
    no_stops = pd.Series(False, index=holdout.index)
    stop_mask = holdout.get("is_stop", no_stops).astype(bool).to_numpy()
    p95_stop_ok = True
    if stop_mask.any():
        p95_pred = np.quantile(pred[stop_mask], 0.95)
        p95_stop_ok = bool(p95_pred >= np.quantile(actual[stop_mask], 0.95))
    res = {
        "median_rel_err": float(np.median(rel)),
        "mean_bias": float(np.mean(err)),
        "p95_stop_conservative": p95_stop_ok,
    }
    res["passed"] = res["median_rel_err"] < 0.25 and res["mean_bias"] >= 0 and p95_stop_ok
    return res
