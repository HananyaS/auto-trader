"""POC data layer (§2): Alpaca SIP bars/quotes, pull plan, rate limiting, Gate 0.

Network-bound pieces take an injectable client so all logic is testable offline. Real runs need
ALPACA_API_KEY/ALPACA_SECRET_KEY and egress to data.alpaca.markets (+ www.sec.gov for Gate 0).

Conventions: bars returned to the research code are end-stamped naive US/Eastern (red-team R2-1),
prices RAW/unadjusted (the universe filter uses unadjusted as-of prices, §56).
"""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from intraday.pipeline import to_end_stamped_et

REQ_PER_MIN = 200  # Alpaca free plan (§49)
PAGE_ROWS = 10_000  # Alpaca market-data max rows per page
RATE_ENV = "ALPACA_DATA_REQ_PER_MIN"  # set lower when the account is shared with live trading


def configured_rate(default: int = REQ_PER_MIN) -> int:
    """Requests/min budget for POC pulls: $ALPACA_DATA_REQ_PER_MIN if set (1..200), else 200."""
    import os

    raw = os.getenv(RATE_ENV, "").strip()
    if not raw:
        return default
    val = int(raw)
    if not 1 <= val <= REQ_PER_MIN:
        raise ValueError(f"{RATE_ENV} must be in 1..{REQ_PER_MIN}, got {val}")
    return val


# --- rate limiting -------------------------------------------------------------


@dataclass
class RateLimiter:
    """Token bucket: at most ``per_minute`` acquisitions per rolling 60 s. Injectable clock."""

    per_minute: int = REQ_PER_MIN
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _stamps: list[float] = field(default_factory=list)

    def acquire(self) -> None:
        now = self.clock()
        self._stamps = [t for t in self._stamps if now - t < 60.0]
        if len(self._stamps) >= self.per_minute:
            wait = 60.0 - (now - self._stamps[0])
            if wait > 0:
                self.sleep(wait)
            now = self.clock()
            self._stamps = [t for t in self._stamps if now - t < 60.0]
        self._stamps.append(now)


# --- pull plan (§49-55) --------------------------------------------------------


@dataclass(frozen=True)
class PullPlan:
    first5_requests: int
    fullday_requests: int
    quote_requests: int

    @property
    def total(self) -> int:
        return self.first5_requests + self.fullday_requests + self.quote_requests

    def hours(self, per_minute: int = REQ_PER_MIN) -> float:
        return self.total / per_minute / 60.0


def plan_requests(
    *,
    n_symbols: int,
    n_days: int,
    n_inplay_namedays: int,
    n_control_namedays: int,
    n_quote_namedays: int,
    symbols_per_request: int = 100,
    pages_per_quote_day: int = 50,
) -> PullPlan:
    """Request budget. First-5-min bars batch many symbols per request; full-day bars are one
    request per name-day; quotes are paginated (~``pages_per_quote_day`` pages per name-day).
    """
    first5 = n_days * math.ceil(n_symbols / symbols_per_request)
    fullday = n_inplay_namedays + n_control_namedays
    quotes = n_quote_namedays * pages_per_quote_day
    return PullPlan(first5, fullday, quotes)


# --- Alpaca source ---------------------------------------------------------------


class AlpacaSource:
    """Historical SIP bars/quotes. ``client`` defaults to alpaca-py's StockHistoricalDataClient."""

    def __init__(self, client=None, *, limiter: RateLimiter | None = None) -> None:
        if client is None:
            import os

            from alpaca.data.historical import StockHistoricalDataClient

            client = StockHistoricalDataClient(
                os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
            )
        self.client = client
        self.limiter = limiter or RateLimiter(per_minute=configured_rate())

    def minute_bars(
        self, symbols, start: pd.Timestamp, end: pd.Timestamp
    ) -> dict[str, pd.DataFrame]:
        """RAW SIP 1-min bars, returned end-stamped naive ET, keyed by symbol."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        self.limiter.acquire()
        req = StockBarsRequest(
            symbol_or_symbols=list(symbols) if not isinstance(symbols, str) else symbols,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            feed=DataFeed.SIP,
            adjustment=Adjustment.RAW,
        )
        df = self.client.get_stock_bars(req).df
        self._charge_pages(df)
        return split_bars_frame(df)

    def daily_bars(self, symbols, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """RAW SIP daily bars -> long frame (symbol, day [naive date], OHLCV)."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        self.limiter.acquire()
        req = StockBarsRequest(
            symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day, start=start, end=end,
            feed=DataFeed.SIP, adjustment=Adjustment.RAW,
        )
        df = self.client.get_stock_bars(req).df
        self._charge_pages(df)
        return split_daily_frame(df)

    def quotes(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """SIP NBBO quotes for one name-day window, index = naive-ET exchange timestamp."""
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockQuotesRequest

        self.limiter.acquire()
        req = StockQuotesRequest(symbol_or_symbols=symbol, start=start, end=end, feed=DataFeed.SIP)
        df = self.client.get_stock_quotes(req).df
        self._charge_pages(df)
        return normalize_quotes(df)

    def _charge_pages(self, df) -> None:
        """alpaca-py follows next_page_token internally (one HTTP request per PAGE_ROWS rows);
        charge the extra pages to the limiter after the fact so the shared-account budget holds."""
        n = 0 if df is None else len(df)
        for _ in range(max(0, math.ceil(n / PAGE_ROWS) - 1)):
            self.limiter.acquire()


def split_bars_frame(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """alpaca-py BarSet.df (MultiIndex symbol, timestamp UTC start-stamped) -> per-symbol frames."""
    if df is None or df.empty:
        return {}
    out = {}
    for sym, g in df.groupby(level=0):
        g = g.droplevel(0)[["open", "high", "low", "close", "volume"]]
        out[str(sym)] = to_end_stamped_et(g)
    return out


def split_daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    """alpaca-py daily BarSet.df -> long frame keyed by (symbol, ET session date)."""
    cols = ["symbol", "day", "open", "high", "low", "close", "volume"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    d = df.reset_index()
    ts = pd.DatetimeIndex(d["timestamp"])
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    d["day"] = ts.tz_convert("America/New_York").tz_localize(None).normalize()
    return d[cols]


def normalize_quotes(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["bid", "ask", "spread_frac"])
    q = df.droplevel(0) if isinstance(df.index, pd.MultiIndex) else df
    q = q.rename(columns={"bid_price": "bid", "ask_price": "ask"})[["bid", "ask"]]
    idx = pd.DatetimeIndex(q.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    q.index = idx.tz_convert("America/New_York").tz_localize(None)
    q = q[(q["bid"] > 0) & (q["ask"] >= q["bid"])]  # drop crossed/empty quotes
    mid = (q["bid"] + q["ask"]) / 2
    return q.assign(spread_frac=(q["ask"] - q["bid"]) / mid)


# --- Gate 0: delisted coverage (§46-48) -----------------------------------------


def parse_form_index(text: str, form_types=("25", "25-NSE")) -> pd.DataFrame:
    """Parse an EDGAR quarterly ``form.idx`` and keep Form 25 / 25-NSE (removal from listing).

    Lines: Form Type | Company Name | CIK | Date Filed | File Name (fixed-width after the header).
    """
    rows = []
    started = False
    for line in io.StringIO(text):
        if line.startswith("-----"):
            started = True
            continue
        if not started or not line.strip():
            continue
        parts = line.rstrip("\n").split()
        if len(parts) < 5:
            continue
        form = parts[0]
        if form not in form_types:
            continue
        filename = parts[-1]
        date_filed = parts[-2]
        cik = parts[-3]
        company = " ".join(parts[1:-3])
        rows.append({"form": form, "company": company, "cik": cik, "date_filed": date_filed,
                     "file": filename})
    out = pd.DataFrame(rows, columns=["form", "company", "cik", "date_filed", "file"])
    out["date_filed"] = pd.to_datetime(out["date_filed"])
    return out


@dataclass(frozen=True)
class Gate0Report:
    coverage: float
    per_year: dict
    passed: bool
    missing: list


def gate0_coverage(
    delisted: pd.DataFrame,
    has_bars_near: Callable[[str, pd.Timestamp], bool],
    *,
    min_per_year: int = 50,
    years=range(2016, 2025),
    required: float = 0.95,
) -> Gate0Report:
    """``delisted`` columns: symbol, last_trade_date. ``has_bars_near(sym, date)`` checks the
    data vendor returns bars near the last trading date. Passes iff coverage >= ``required`` and
    every year in ``years`` has >= ``min_per_year`` sampled tickers.
    """
    d = delisted.copy()
    d["year"] = pd.to_datetime(d["last_trade_date"]).dt.year
    per_year = {int(y): int((d["year"] == y).sum()) for y in years}
    ok = [bool(has_bars_near(r.symbol, pd.Timestamp(r.last_trade_date))) for r in d.itertuples()]
    coverage = float(sum(ok) / len(ok)) if ok else 0.0
    missing = [r.symbol for r, good in zip(d.itertuples(), ok, strict=True) if not good]
    passed = coverage >= required and all(per_year[y] >= min_per_year for y in per_year)
    return Gate0Report(coverage, per_year, passed, missing)
