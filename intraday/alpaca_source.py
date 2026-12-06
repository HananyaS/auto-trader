"""Alpaca-backed ``DataSource`` for ``run_poc.run`` (§2 pull plan, cached + resumable).

Pulls (all RAW SIP, cached under ``cache_dir`` as parquet so an interrupted nightly pull resumes):
  daily bars       all symbols (+SPY for the VIX proxy), batched so one call ~= one page
  first-5-min bars all symbols x all sessions (RVOL5 + 14-session baselines), one cache file/day
  full-day bars    only in-play + control name-days, fetched per day via ``prefetch``
  quotes           only the fill-validation sample, a window around each decision
Every page is charged to the shared rate limiter ($ALPACA_DATA_REQ_PER_MIN; the paper account is
shared with another strategy, so keep it at <= 100).

Approximations (documented in docs/DECISIONS.md):
  - prior VIX: SPY 20-session realized vol x sqrt(252) x 100 as of D-1 (VIX is not on Alpaca);
    used only for the regime terciles.
  - vol_profile: None (rvol_tod is NaN on this path; RVOL5 carries the relative-volume signal).
  - universe: caller-supplied symbol list; ``alpaca_universe`` lists active + inactive
    NASDAQ/NYSE assets (inactive keeps delisted names in, Gate 0 checks coverage).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from intraday.config import PARAMS
from intraday.data import PAGE_ROWS, AlpacaSource
from intraday.session import ET, session, sessions_between

VIX_PROXY = "SPY"
_EXCLUDE_WORDS = ("ETF", "ETN", "TRUST", "FUND", "WARRANT", "UNIT", "RIGHT", "PREFERRED", "NOTE")


def alpaca_universe(trading_client=None) -> list[str]:
    """NASDAQ/NYSE US equities, active AND inactive (survivorship), excluding obvious non-common
    instruments by symbol shape and name. Needs trading-API access (paper keys work)."""
    if trading_client is None:
        import os

        from alpaca.trading.client import TradingClient

        trading_client = TradingClient(os.environ["ALPACA_API_KEY"],
                                       os.environ["ALPACA_SECRET_KEY"], paper=True)
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    out = set()
    for status in (AssetStatus.ACTIVE, AssetStatus.INACTIVE):
        assets = trading_client.get_all_assets(
            GetAssetsRequest(status=status, asset_class=AssetClass.US_EQUITY))
        for a in assets:
            exch = str(getattr(a.exchange, "value", a.exchange)).upper()
            name = (a.name or "").upper()
            if exch not in ("NASDAQ", "NYSE") or not a.symbol.isalpha():
                continue
            if any(w in name for w in _EXCLUDE_WORDS):
                continue
            out.add(a.symbol)
    return sorted(out)


def _utc(ts_naive_et: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts_naive_et).tz_localize(ET).tz_convert("UTC")


class AlpacaDataSource:
    def __init__(
        self,
        symbols: list[str],
        start: str,
        end: str,
        *,
        cache_dir: str | Path = "data_cache/intraday",
        source: AlpacaSource | None = None,
        warmup_sessions: int = 30,
        bars_batch: int = 25,  # 25 x 390 ~= one 10k-row page
        first5_batch: int = 1900,  # 1900 x 5 ~= one page
    ) -> None:
        self.symbols = sorted(set(symbols))
        self.source = source or AlpacaSource()
        self.cache = Path(cache_dir)
        for sub in ("first5", "bars", "quotes"):
            (self.cache / sub).mkdir(parents=True, exist_ok=True)
        self._sessions = [pd.Timestamp(d).tz_localize(None) for d in sessions_between(start, end)]
        lead = pd.Timestamp(start) - pd.Timedelta(days=int(warmup_sessions * 1.6) + 10)
        warm = [pd.Timestamp(d).tz_localize(None) for d in sessions_between(lead, start)]
        self._all = sorted(set(warm[-warmup_sessions:] + self._sessions))
        self.bars_batch, self.first5_batch = bars_batch, first5_batch
        self._day_bars: dict = {}
        self._load_daily()
        self._load_first5()

    # --- bulk pulls ---------------------------------------------------------------
    def _load_daily(self) -> None:
        path = self.cache / "daily.parquet"
        want = [*self.symbols, VIX_PROXY]
        if path.exists():
            daily = pd.read_parquet(path)
        else:
            per = max(1, PAGE_ROWS // max(1, len(self._all)))
            start, end = _utc(self._all[0]), _utc(self._all[-1] + pd.Timedelta(hours=23))
            parts = [self.source.daily_bars(want[i:i + per], start, end)
                     for i in range(0, len(want), per)]
            daily = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            daily.to_parquet(path)
        piv = {k: daily.pivot_table(index="day", columns="symbol", values=k)
               .reindex(index=self._all) for k in ("open", "high", "low", "close", "volume")}
        self._open, self._close = piv["open"], piv["close"]
        prev_c = piv["close"].shift(1)
        tr = np.maximum(piv["high"] - piv["low"],
                        np.maximum((piv["high"] - prev_c).abs(), (piv["low"] - prev_c).abs()))
        self._atr14 = tr.rolling(PARAMS.atr_daily_lookback).mean().shift(1)
        self._adv = (piv["close"] * piv["volume"]).rolling(20).mean().shift(1)
        if VIX_PROXY in piv["close"]:
            lr = np.log(piv["close"][VIX_PROXY]).diff()
            self._vix = (lr.rolling(20).std() * math.sqrt(252) * 100).shift(1)
        else:
            self._vix = pd.Series(np.nan, index=self._all)

    def _load_first5(self) -> None:
        vols = []
        for d in self._all:
            path = self.cache / "first5" / f"{d.date()}.parquet"
            if not path.exists():
                sess = session(d)
                t0, t1 = _utc(sess.open), _utc(sess.open + pd.Timedelta(minutes=5))
                rows = {}
                for i in range(0, len(self.symbols), self.first5_batch):
                    got = self.source.minute_bars(self.symbols[i:i + self.first5_batch], t0, t1)
                    rows.update({s: float(b["volume"].sum()) for s, b in got.items()})
                pd.DataFrame({"symbol": list(rows), "vol": list(rows.values())}) \
                    .to_parquet(path)
            f = pd.read_parquet(path)
            vols.append(f.assign(day=d))
        f5 = pd.concat(vols, ignore_index=True) if vols else pd.DataFrame(
            columns=["symbol", "vol", "day"])
        mat = f5.pivot_table(index="day", columns="symbol", values="vol").reindex(index=self._all)
        base = mat.rolling(PARAMS.rvol_window, min_periods=PARAMS.rvol_window).mean().shift(1)
        self._rvol5 = mat / base

    # --- DataSource protocol ------------------------------------------------------
    def sessions(self) -> list[pd.Timestamp]:
        return list(self._sessions)

    def day_table(self, day) -> pd.DataFrame:
        d = pd.Timestamp(day)
        syms = [s for s in self.symbols if s in self._close.columns]
        pc = self._close.shift(1).loc[d, syms]
        op = self._open.loc[d, syms]
        rv = self._rvol5.reindex(columns=syms).loc[d] if d in self._rvol5.index else np.nan
        t = pd.DataFrame({"symbol": syms, "prior_close": pc.to_numpy(),
                          "rvol5": np.asarray(rv, dtype=float),
                          "gap": (op / pc - 1).to_numpy(),
                          "adv": self._adv.loc[d, syms].to_numpy()})
        return t[np.isfinite(t["prior_close"])].reset_index(drop=True)

    def prefetch(self, day, symbols) -> None:
        d = pd.Timestamp(day)
        path = self.cache / "bars" / f"{d.date()}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        held = set(have["symbol"]) if not have.empty else set()
        missing = sorted(set(symbols) - held)
        if missing:
            sess = session(d)
            t0, t1 = _utc(sess.open), _utc(sess.close)
            parts = [have] if not have.empty else []
            for i in range(0, len(missing), self.bars_batch):
                got = self.source.minute_bars(missing[i:i + self.bars_batch], t0, t1)
                for s in missing[i:i + self.bars_batch]:
                    b = got.get(s)
                    if b is None or b.empty:  # cache the absence so it is not re-requested
                        b = pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                                         index=pd.DatetimeIndex([], name="ts"))
                    parts.append(b.rename_axis("ts").reset_index().assign(symbol=s))
            have = pd.concat(parts, ignore_index=True)
            have.to_parquet(path)
        self._day_bars = {d: have}

    def minute_bars(self, symbol: str, day) -> pd.DataFrame:
        d = pd.Timestamp(day)
        if d not in self._day_bars or symbol not in set(self._day_bars[d]["symbol"]):
            self.prefetch(d, [symbol])
        f = self._day_bars[d]
        b = f[f["symbol"] == symbol].set_index("ts")[["open", "high", "low", "close", "volume"]]
        return b.astype(float).sort_index()

    def prior_daily_atr14(self, symbol: str, day) -> float:
        v = self._atr14.at[pd.Timestamp(day), symbol] if symbol in self._atr14 else np.nan
        return float(v)

    def vol_profile(self, symbol: str, day):
        return None

    def prior_vix(self, day) -> float:
        return float(self._vix.get(pd.Timestamp(day), np.nan))

    def quotes(self, symbol: str, day, start=None, end=None) -> pd.DataFrame:
        sess = session(day)
        start = pd.Timestamp(start) if start is not None else sess.open
        end = pd.Timestamp(end) if end is not None else sess.close
        name = f"{sess.day.date()}_{symbol}_{start:%H%M%S}_{end:%H%M}.parquet"
        path = self.cache / "quotes" / name
        if path.exists():
            return pd.read_parquet(path)
        q = self.source.quotes(symbol, _utc(start), _utc(end))
        q.to_parquet(path)
        return q
