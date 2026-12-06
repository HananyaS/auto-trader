"""Synthetic minute-bar market for pipeline tests and planted-signal power runs (§3 D).

Produces end-stamped naive-ET 1-min bars for a session (red-team R2-1 convention). Pure numpy
random walk with optional drift; nothing here is fit to real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday.session import Session


def session_bars(
    sess: Session,
    *,
    start_price: float = 20.0,
    vol_per_min: float = 0.002,
    drift_per_min: float = 0.0,
    base_volume: float = 20_000.0,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int((sess.close - sess.open) / pd.Timedelta(minutes=1))
    rets = rng.normal(drift_per_min, vol_per_min, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    wick = np.abs(rng.normal(0, vol_per_min / 2, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    volume = base_volume * rng.lognormal(0, 0.5, n)
    idx = pd.date_range(sess.open + pd.Timedelta(minutes=1), periods=n, freq="1min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


def feature_book(
    n_days: int = 140,
    per_day: int = 30,
    *,
    signal: float = 0.0,
    cost_r: float = 0.1,
    nan_frac: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Candidates with features for GBM runs. P(win) = sigmoid(-0.7 + signal * x1); x2 is noise.

    Win -> r_gross = +2 (target), loss -> -1 (stop); ``r`` is net of a constant ``cost_r``.
    """
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    p = 1 / (1 + np.exp(-(-0.7 + signal * x1)))
    win = rng.random(n) < p
    r_gross = np.where(win, 2.0, -1.0)
    df = pd.DataFrame(
        {
            "day": np.repeat(np.arange(n_days), per_day),
            "tod_bucket": np.tile(np.arange(per_day) % 12, n_days),
            "x1": x1,
            "x2": x2,
            "r_gross": r_gross,
            "r": r_gross - cost_r,
            "cost_r": cost_r,
            "cost_r_ex_ante": cost_r,
        }
    )
    if nan_frac:
        df.loc[rng.random(n) < nan_frac, "x2"] = np.nan
    return df


def candidate_book(
    n_days: int = 200,
    per_day: int = 20,
    *,
    edge_r: float = 0.0,
    noise_sd: float = 1.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Labelled-candidate book at the R level (fast; for sort/PASS power runs).

    ``score`` is a candidate feature; when ``edge_r`` > 0 the top-decile-by-score candidates get
    +edge_r mean R (a planted rule), everything else is pure noise around a small negative mean
    (costs). Days are trading-day integers.
    """
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day = np.repeat(np.arange(n_days), per_day)
    score = rng.normal(0, 1, n)
    r = rng.normal(-0.05, noise_sd, n)
    if edge_r:
        top = score >= np.quantile(score, 0.9)
        r[top] += edge_r
    return pd.DataFrame({"day": day, "score": score, "r": r})


class SyntheticMarket:
    """Deterministic synthetic ``DataSource`` for end-to-end runs (``run_poc.run``).

    ``n_symbols`` names with a daily random-walk close; each name-day is "in play" with
    probability ``p_in_play`` (RVOL5 in [5, 15], wider gaps, 1.5x intraday vol). Minute bars are a
    driftless random walk unless ``inplay_drift_per_min`` plants a trend on in-play days. NOTHING
    here is fit to real data — a null market should produce no edge (and a POWER_NOT_MET /
    non-PASS verdict).
    """

    def __init__(
        self,
        start: str = "2022-01-03",
        end: str = "2024-12-31",
        *,
        n_symbols: int = 40,
        p_in_play: float = 0.1,
        inplay_drift_per_min: float = 0.0,
        seed: int = 0,
    ) -> None:
        from intraday.session import sessions_between

        self._sessions = [pd.Timestamp(d).tz_localize(None) for d in sessions_between(start, end)]
        self.seed = seed
        self.drift = inplay_drift_per_min
        rng = np.random.default_rng(seed)
        n_days = len(self._sessions)
        self.symbols = [f"SYN{i:03d}" for i in range(n_symbols)]
        self.sigma = dict(zip(self.symbols, rng.uniform(0.001, 0.003, n_symbols), strict=True))
        self.base_vol = dict(zip(self.symbols, rng.uniform(5e3, 5e4, n_symbols), strict=True))
        p0 = rng.uniform(5, 80, n_symbols)
        daily = rng.normal(0, 0.02, (n_days + 1, n_symbols))
        closes = p0 * np.exp(np.cumsum(daily, axis=0))  # row k = close of session k-1
        self._prior_close = pd.DataFrame(closes[:-1], index=self._sessions, columns=self.symbols)
        self._in_play = pd.DataFrame(rng.random((n_days, n_symbols)) < p_in_play,
                                     index=self._sessions, columns=self.symbols)
        rv = np.where(self._in_play, rng.uniform(5, 15, self._in_play.shape),
                      np.minimum(rng.lognormal(0, 0.4, self._in_play.shape), 4.9))
        self._rvol5 = pd.DataFrame(rv, index=self._sessions, columns=self.symbols)
        gap = np.where(self._in_play, rng.normal(0, 0.06, rv.shape), rng.normal(0, 0.01, rv.shape))
        self._gap = pd.DataFrame(gap, index=self._sessions, columns=self.symbols)
        vix = np.empty(n_days)
        v = 18.0
        for k in range(n_days):
            v = max(9.0, 18 + 0.97 * (v - 18) + rng.normal(0, 1.2))
            vix[k] = v
        self._vix = pd.Series(vix, index=self._sessions)
        self._bars_cache: dict = {}

    def _key(self, symbol: str, day) -> int:
        import zlib

        return zlib.crc32(f"{self.seed}:{symbol}:{pd.Timestamp(day).date()}".encode())

    # --- DataSource protocol ---------------------------------------------------------
    def sessions(self) -> list[pd.Timestamp]:
        return list(self._sessions)

    def day_table(self, day) -> pd.DataFrame:
        d = pd.Timestamp(day)
        pc = self._prior_close.loc[d]
        return pd.DataFrame({
            "symbol": self.symbols,
            "prior_close": pc.to_numpy(),
            "rvol5": self._rvol5.loc[d].to_numpy(),
            "gap": self._gap.loc[d].to_numpy(),
            "adv": pc.to_numpy() * np.array([self.base_vol[s] for s in self.symbols]) * 390,
        })

    def minute_bars(self, symbol: str, day) -> pd.DataFrame:
        from intraday.session import session

        d = pd.Timestamp(day)
        key = (symbol, d)
        if key not in self._bars_cache:
            if len(self._bars_cache) > 512:
                self._bars_cache.clear()
            in_play = bool(self._in_play.at[d, symbol])
            bars = session_bars(
                session(d),
                start_price=float(self._prior_close.at[d, symbol] * (1 + self._gap.at[d, symbol])),
                vol_per_min=self.sigma[symbol] * (1.5 if in_play else 1.0),
                drift_per_min=self.drift if in_play else 0.0,
                base_volume=self.base_vol[symbol] * float(self._rvol5.at[d, symbol]),
                seed=self._key(symbol, d),
            )
            self._bars_cache[key] = bars
        return self._bars_cache[key]

    def prior_daily_atr14(self, symbol: str, day) -> float:
        return float(self._prior_close.at[pd.Timestamp(day), symbol] * self.sigma[symbol]
                     * np.sqrt(390))

    def vol_profile(self, symbol: str, day) -> pd.Series:
        per_min = self.base_vol[symbol] * np.exp(0.125)  # lognormal(0, 0.5) mean
        return pd.Series(per_min * np.arange(1, 391), index=range(1, 391))

    def prior_vix(self, day) -> float:
        return float(self._vix.loc[pd.Timestamp(day)])

    def quotes(self, symbol: str, day, start=None, end=None) -> pd.DataFrame:
        from intraday.pipeline import default_spread_frac
        from intraday.quotepath import quotes_from_bars

        bars = self.minute_bars(symbol, day)
        sf = default_spread_frac(float(bars["close"].iloc[0]), 30, 1.0)
        return quotes_from_bars(bars, sf, seed=self._key(symbol, day) % 2**31)
