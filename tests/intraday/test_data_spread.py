"""§2 data layer (offline, injected fakes) and §75-78 spread-model calibration/validation."""

import types

import numpy as np
import pandas as pd
import pytest

from intraday.data import (
    AlpacaSource,
    RateLimiter,
    gate0_coverage,
    normalize_quotes,
    parse_form_index,
    plan_requests,
    split_bars_frame,
)
from intraday.pipeline import label_name_day
from intraday.session import session
from intraday.spread import SpreadModel, validate
from intraday.synth import session_bars

# --- rate limiter / pull plan ----------------------------------------------------


def test_rate_limiter_blocks_201st_request():
    now = [0.0]
    slept = []
    lim = RateLimiter(per_minute=200, clock=lambda: now[0], sleep=lambda s: slept.append(s))
    for _ in range(200):
        lim.acquire()
    assert slept == []
    lim.acquire()
    assert slept and slept[0] == pytest.approx(60.0)


def test_rate_limiter_window_slides():
    now = [0.0]
    slept = []
    lim = RateLimiter(per_minute=2, clock=lambda: now[0], sleep=lambda s: slept.append(s))
    lim.acquire()
    now[0] = 30.0
    lim.acquire()
    now[0] = 61.0  # first stamp expired
    lim.acquire()
    assert slept == []


def test_pull_plan_arithmetic():
    p = plan_requests(n_symbols=8_000, n_days=2_250, n_inplay_namedays=60_000,
                      n_control_namedays=0, n_quote_namedays=2_000, pages_per_quote_day=50)
    assert p.first5_requests == 2_250 * 80
    assert p.fullday_requests == 60_000 and p.quote_requests == 100_000
    assert p.hours() == pytest.approx(p.total / 200 / 60)


# --- Alpaca normalization (fake client) ------------------------------------------


def _fake_barset():
    idx = pd.MultiIndex.from_tuples(
        [("AAA", pd.Timestamp("2021-01-04 14:30", tz="UTC")),
         ("AAA", pd.Timestamp("2021-01-04 14:31", tz="UTC")),
         ("BBB", pd.Timestamp("2021-01-04 14:30", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    return pd.DataFrame(
        {"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3],
         "volume": [10, 20, 30], "trade_count": [1, 1, 1], "vwap": [1, 2, 3]},
        index=idx, dtype=float,
    )


def test_split_bars_frame_end_stamped_et():
    out = split_bars_frame(_fake_barset())
    assert set(out) == {"AAA", "BBB"}
    assert list(out["AAA"].index) == [pd.Timestamp("2021-01-04 09:31"),
                                      pd.Timestamp("2021-01-04 09:32")]
    assert list(out["AAA"].columns) == ["open", "high", "low", "close", "volume"]


def test_normalize_quotes_drops_crossed_and_computes_spread():
    idx = pd.MultiIndex.from_tuples(
        [("AAA", pd.Timestamp("2021-01-04 14:35:00.1", tz="UTC")),
         ("AAA", pd.Timestamp("2021-01-04 14:35:00.2", tz="UTC")),
         ("AAA", pd.Timestamp("2021-01-04 14:35:00.3", tz="UTC"))])
    raw = pd.DataFrame({"bid_price": [9.99, 10.05, 0.0], "ask_price": [10.01, 10.00, 10.0]},
                       index=idx)
    q = normalize_quotes(raw)
    assert len(q) == 1  # crossed and zero-bid quotes removed
    assert q.index[0] == pd.Timestamp("2021-01-04 09:35:00.1")
    assert q["spread_frac"].iloc[0] == pytest.approx(0.02 / 10.0)


def test_alpaca_source_with_fake_client_uses_limiter():
    calls = []
    client = types.SimpleNamespace(
        get_stock_bars=lambda req: calls.append(req) or types.SimpleNamespace(df=_fake_barset()),
    )
    acquired = []
    lim = types.SimpleNamespace(acquire=lambda: acquired.append(1))
    src = AlpacaSource(client, limiter=lim)
    bars = src.minute_bars(["AAA", "BBB"], pd.Timestamp("2021-01-04"), pd.Timestamp("2021-01-05"))
    assert set(bars) == {"AAA", "BBB"} and len(acquired) == 1
    req = calls[0]
    assert req.feed.name == "SIP" and req.adjustment.name == "RAW"


# --- Gate 0 -----------------------------------------------------------------------

FORM_IDX = """Description:  Master Index of EDGAR Dissemination Feed by Form Type
Form Type   Company Name          CIK         Date Filed  File Name
--------------------------------------------------------------------------------
10-K        ACME CORP             1000001     2019-03-01  edgar/data/1000001/a.txt
25          OLD WIDGETS INC       1000002     2019-05-14  edgar/data/1000002/b.txt
25-NSE      GONE HOLDINGS CO      1000003     2019-06-02  edgar/data/1000003/c.txt
"""


def test_parse_form_index_keeps_form25_only():
    df = parse_form_index(FORM_IDX)
    assert list(df["form"]) == ["25", "25-NSE"]
    assert list(df["cik"]) == ["1000002", "1000003"]
    assert df.loc[0, "company"] == "OLD WIDGETS INC"
    assert df["date_filed"].dt.year.tolist() == [2019, 2019]


def _delisted(n_per_year=50, years=range(2016, 2025)):
    rows = [{"symbol": f"D{y}{i}", "last_trade_date": f"{y}-06-15"}
            for y in years for i in range(n_per_year)]
    return pd.DataFrame(rows)


def test_gate0_passes_with_full_coverage():
    rep = gate0_coverage(_delisted(), lambda s, d: True)
    assert rep.passed and rep.coverage == 1.0 and rep.missing == []


def test_gate0_fails_on_low_coverage_or_thin_year():
    d = _delisted()
    bad = set(d["symbol"].iloc[:40])  # 40/450 missing -> 91% < 95%
    rep = gate0_coverage(d, lambda s, _d: s not in bad)
    assert not rep.passed and len(rep.missing) == 40
    thin = _delisted(n_per_year=49)
    assert not gate0_coverage(thin, lambda s, d: True).passed


# --- spread model ------------------------------------------------------------------


LEVEL = {0: 0.012, 1: 0.006, 2: 0.003, 3: 0.0015, 4: 0.0008}  # by price bucket


def _quote_sample(n=4000, seed=0, stop_frac=0.1):
    rng = np.random.default_rng(seed)
    price = rng.choice([3, 7, 15, 30, 80], n).astype(float)
    bucket = np.searchsorted([2, 5, 10, 20, 50], price, side="right") - 1
    base = np.array([LEVEL[b] for b in bucket])
    is_stop = rng.random(n) < stop_frac
    spread = base * rng.lognormal(0, 0.12, n) * np.where(is_stop, 3.0, 1.0)
    return pd.DataFrame({
        "price": price, "tod_min": rng.uniform(0, 390, n), "rvol5": rng.uniform(5, 20, n),
        "year": rng.choice([2019, 2020, 2021], n), "spread_frac": spread, "is_stop": is_stop,
    })


def test_spread_model_validates_conservative():
    model = SpreadModel().fit(_quote_sample(seed=1))
    res = validate(model, _quote_sample(seed=2))
    assert res["passed"], res
    assert res["mean_bias"] >= 0
    assert model.stop_tail_mult > 2.5  # learned the ~3x widening at stops


def test_optimistic_spread_model_fails_validation():
    model = SpreadModel(quantile=0.2).fit(_quote_sample(seed=1))
    assert not validate(model, _quote_sample(seed=2))["passed"]


def test_spread_model_plugs_into_pipeline():
    s = session("2021-01-04")
    model = SpreadModel().fit(_quote_sample(seed=3))
    df = label_name_day(session_bars(s, seed=7), s, "SYN", 0.8, spread_frac_fn=model)
    assert len(df) and (df["spread_frac"] > 0).all()
    stops = df[df["exit_reason"] == "stop"]
    nonstops = df[df["exit_reason"] != "stop"]
    if len(stops) and len(nonstops):
        assert stops["cost_r"].mean() > nonstops["cost_r"].mean()  # stop tail charged


def test_configured_rate_for_shared_account(monkeypatch):
    from intraday.data import RATE_ENV, configured_rate

    monkeypatch.delenv(RATE_ENV, raising=False)
    assert configured_rate() == 200
    monkeypatch.setenv(RATE_ENV, "100")
    assert configured_rate() == 100
    monkeypatch.setenv(RATE_ENV, "500")  # above the plan limit -> rejected
    with pytest.raises(ValueError):
        configured_rate()
