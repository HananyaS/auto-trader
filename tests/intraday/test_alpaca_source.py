"""AlpacaDataSource against a fake AlpacaSource (no network): RVOL5 baseline, gap, ADV, ATR,
per-day caching of full-day bars, page charging to the shared rate limiter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday.alpaca_source import AlpacaDataSource
from intraday.data import AlpacaSource, RateLimiter
from intraday.session import session, sessions_between
from intraday.synth import session_bars


class FakeSource:
    def __init__(self):
        self.calls = {"daily": 0, "minute": 0, "quotes": 0}
        self.minute_symbols: list[list[str]] = []

    def daily_bars(self, symbols, start, end):
        self.calls["daily"] += 1
        days = [pd.Timestamp(d).tz_localize(None) for d in sessions_between(
            start.tz_convert("America/New_York").tz_localize(None).normalize(),
            end.tz_convert("America/New_York").tz_localize(None).normalize())]
        rows = []
        for s in symbols:
            for k, d in enumerate(days):
                px = 10.0 + k * 0.1
                rows.append((s, d, px, px * 1.02, px * 0.98, px + 0.05, 1e6))
        return pd.DataFrame(rows, columns=["symbol", "day", "open", "high", "low", "close",
                                           "volume"])

    def minute_bars(self, symbols, start, end):
        self.calls["minute"] += 1
        self.minute_symbols.append(list(symbols))
        day = start.tz_convert("America/New_York").tz_localize(None).normalize()
        sess = session(day)
        full = (end - start) > pd.Timedelta(minutes=5)
        out = {}
        for i, s in enumerate(symbols):
            b = session_bars(sess, start_price=10.0, seed=i)
            if not full:
                b = b.iloc[:5].copy()
                # AAA spikes 10x on the last session -> RVOL5 ~ 10
                b["volume"] = 1000.0 * (10 if (s == "AAA" and day == END) else 1)
            out[s] = b
        return out

    def quotes(self, symbol, start, end):
        self.calls["quotes"] += 1
        return pd.DataFrame({"bid": [9.9], "ask": [10.0]},
                            index=[start.tz_convert("America/New_York").tz_localize(None)])


START, END = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-08")


@pytest.fixture()
def ds(tmp_path):
    fake = FakeSource()
    return AlpacaDataSource(["AAA", "BBB"], str(START.date()), str(END.date()),
                            cache_dir=tmp_path, source=fake, warmup_sessions=20), fake


def test_day_table_fields(ds):
    src, _ = ds
    t = src.day_table(END).set_index("symbol")
    assert t.loc["AAA", "rvol5"] == pytest.approx(10.0)
    assert t.loc["BBB", "rvol5"] == pytest.approx(1.0)
    prev = src._close.shift(1).loc[END, "AAA"]
    assert t.loc["AAA", "prior_close"] == pytest.approx(prev)
    assert t.loc["AAA", "gap"] == pytest.approx(src._open.loc[END, "AAA"] / prev - 1)
    assert t.loc["AAA", "adv"] > 0
    assert src.prior_daily_atr14("AAA", END) > 0
    assert np.isfinite(src.prior_vix(END))


def test_prefetch_caches_and_batches(ds, tmp_path):
    src, fake = ds
    n0 = fake.calls["minute"]
    src.prefetch(END, ["AAA", "BBB"])
    assert fake.calls["minute"] == n0 + 1 and fake.minute_symbols[-1] == ["AAA", "BBB"]
    b = src.minute_bars("AAA", END)
    assert len(b) == 390 and b.index.max() == session(END).close
    src.minute_bars("BBB", END)
    assert fake.calls["minute"] == n0 + 1  # served from the day cache
    again = AlpacaDataSource(["AAA", "BBB"], str(START.date()), str(END.date()),
                             cache_dir=tmp_path, source=fake, warmup_sessions=20)
    calls = dict(fake.calls)
    again.minute_bars("AAA", END)
    assert fake.calls == calls  # everything on disk: no new requests (resumable)


def test_quotes_cached(ds):
    src, fake = ds
    t0 = pd.Timestamp(f"{END.date()} 10:00")
    src.quotes("AAA", END, start=t0, end=t0 + pd.Timedelta(minutes=60))
    src.quotes("AAA", END, start=t0, end=t0 + pd.Timedelta(minutes=60))
    assert fake.calls["quotes"] == 1


def test_page_charging():
    stamps = []
    lim = RateLimiter(per_minute=1000, clock=lambda: 0.0, sleep=lambda s: None)
    src = AlpacaSource(client=object(), limiter=lim)
    src._charge_pages(pd.DataFrame({"a": range(25_000)}))
    stamps = lim._stamps
    assert len(stamps) == 2  # 3 pages -> 2 extra acquisitions (the first was charged up front)
