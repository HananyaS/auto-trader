"""Pipeline-gap closures: fast labels, halts, context features, label family, quote-path fills,
H2 compare, holdout seal, vectorized in-play, Bonferroni sorts, Alpaca adapter (fake client)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday.config import PARAMS
from intraday.labeling import triple_barrier, triple_barrier_arrays
from intraday.pipeline import CONFIG_FAMILY, config_name, cum_vol_profile, halted_at, label_name_day
from intraday.quotepath import compare_fill_paths, quote_path_fill, quotes_from_bars
from intraday.run_poc import HoldoutSeal
from intraday.session import session
from intraday.sorts import sort_report
from intraday.synth import SyntheticMarket, session_bars
from intraday.universe import is_in_play, select_in_play

DAY = "2024-03-05"


@pytest.fixture(scope="module")
def sess():
    return session(DAY)


@pytest.fixture(scope="module")
def bars(sess):
    return session_bars(sess, start_price=20.0, vol_per_min=0.003, seed=3)


# --- fast labeling ----------------------------------------------------------------


def test_triple_barrier_arrays_matches_reference(sess, bars):
    rng = np.random.default_rng(0)
    idx = bars.index.to_numpy()
    o, h, lo, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    for _ in range(200):
        pos = int(rng.integers(5, len(bars) - 10))
        t = bars.index[pos]
        entry = float(bars["close"].iloc[pos]) * 1.0005
        stop = entry * (1 - rng.uniform(0.002, 0.02))
        target = entry + rng.uniform(0.5, 3) * (entry - stop)
        tl = int(rng.choice([30, 60, 120]))
        ref = triple_barrier(bars, t, entry, stop, target, time_limit_min=tl, t_exit=sess.t_exit)
        deadline = np.datetime64(min(t + pd.Timedelta(minutes=tl), sess.t_exit))
        fast = triple_barrier_arrays(idx, o, h, lo, c, np.datetime64(t), entry, stop, target,
                                     deadline, np.datetime64(sess.t_exit))
        assert fast.exit_reason == ref.exit_reason
        assert fast.outcome_r == pytest.approx(ref.outcome_r)
        assert pd.Timestamp(fast.exit_time) == pd.Timestamp(ref.exit_time)
        assert fast.same_bar_both == ref.same_bar_both


# --- halts -------------------------------------------------------------------------


def test_halted_at_detects_print_gap():
    idx = pd.date_range("2024-03-05 09:31", periods=10, freq="1min").to_numpy()
    assert not halted_at(idx, np.datetime64("2024-03-05 09:40"), 5)
    assert halted_at(idx, np.datetime64("2024-03-05 09:46"), 5)
    assert halted_at(idx, np.datetime64("2024-03-05 09:30"), 5)  # nothing printed yet


def test_no_entry_during_halt_and_labels_span_it(sess, bars):
    ts = bars.index
    halt = (ts > pd.Timestamp(f"{DAY} 10:30")) & (ts <= pd.Timestamp(f"{DAY} 10:45"))
    df = label_name_day(bars[~halt], sess, "X", 0.6)
    times = set(df["entry_time"])
    for t in ("10:40", "10:45"):
        assert pd.Timestamp(f"{DAY} {t}") not in times
    assert pd.Timestamp(f"{DAY} 10:30") in times  # last print 10:30 -> tradable
    # a 10:30 candidate is labelled on post-reopen bars (never on bars inside the gap)
    row = df[df["entry_time"] == pd.Timestamp(f"{DAY} 10:30")].iloc[0]
    assert not (pd.Timestamp(f"{DAY} 10:30") < row["exit_time"] <= pd.Timestamp(f"{DAY} 10:45"))


# --- context features / family -------------------------------------------------------


def test_context_features_and_precost(sess, bars):
    prior_close = 19.0
    df = label_name_day(bars, sess, "X", 0.6, rvol5=7.0, prior_close=prior_close)
    assert df["gap"].iloc[0] == pytest.approx(bars["open"].iloc[0] / prior_close - 1)
    assert (df["quoted_spread"] == df["spread_frac"]).all()
    assert (df["rvol5"] == 7.0).all()
    assert df["rvol_tod"].isna().all()  # no profile supplied
    # pre-cost R is mid-to-mid: it exceeds gross R (which pays the entry half-spread)
    assert (df["r_precost"] > df["r_gross"]).all()
    assert (df["r"] < df["r_gross"]).all()


def test_rvol_tod_is_causal(sess, bars):
    prof = cum_vol_profile([bars, bars], [sess.open, sess.open])
    assert prof.index.min() == 1 and prof.index.max() == 390
    a = label_name_day(bars, sess, "X", 0.6, vol_profile=prof)
    future = bars.copy()
    future.loc[future.index > pd.Timestamp(f"{DAY} 12:00"), "volume"] *= 50
    b = label_name_day(future, sess, "X", 0.6, vol_profile=prof)
    early = a["entry_time"] <= pd.Timestamp(f"{DAY} 12:00")
    assert np.allclose(a.loc[early, "rvol_tod"], b.loc[early, "rvol_tod"])
    # at the profile's own day rvol_tod ~= 1
    assert a["rvol_tod"].median() == pytest.approx(1.0, rel=1e-6)


def test_label_family_nine_configs(sess, bars):
    df = label_name_day(bars, sess, "X", 0.6, configs=CONFIG_FAMILY)
    assert len(CONFIG_FAMILY) == 9
    assert set(df["config"]) == {config_name(s, t) for s, t in CONFIG_FAMILY}
    # wider stops -> larger risk for the same candidate
    t0 = df["entry_time"].min()
    r = df[(df["entry_time"] == t0) & (df["time_limit_min"] == 30)].set_index("stop_mult")["risk"]
    assert r[0.75] < r[1.0] < r[1.5]
    # longer time limits never place candidates later than T_exit - limit
    for tl, g in df.groupby("time_limit_min"):
        assert g["entry_time"].max() <= sess.t_exit - pd.Timedelta(minutes=int(tl))


# --- quote path ----------------------------------------------------------------------


def _q(rows):
    return pd.DataFrame(rows, columns=["ts", "bid", "ask"]).set_index("ts")


T = pd.Timestamp(f"{DAY} 10:00")
TX = pd.Timestamp(f"{DAY} 15:55")


def s(sec):
    return T + pd.Timedelta(seconds=sec)


def test_quote_entry_limit_and_no_fill():
    # decision spread 0.10 -> limit = ask + 0.05; next ask 10.20 > 10.15 -> no fill
    q = _q([(s(-5), 9.95, 10.05), (s(1), 10.10, 10.20)])
    f = quote_path_fill(q, decision_t=T, stop=9.5, target=11, time_limit_min=60, t_exit=TX)
    assert not f.filled
    q2 = _q([(s(-5), 9.95, 10.05), (s(0.1), 9.9, 10.0)])  # before latency only
    assert not quote_path_fill(q2, decision_t=T, stop=9.5, target=11, time_limit_min=60,
                               t_exit=TX).filled


def test_quote_stop_target_time():
    base = [(s(-5), 9.95, 10.05), (s(1), 9.96, 10.06)]
    stop = quote_path_fill(_q([*base, (s(30), 9.40, 9.50)]), decision_t=T, stop=9.5, target=11,
                           time_limit_min=60, t_exit=TX, fee_bps=0)
    assert stop.exit_reason == "stop" and stop.exit == pytest.approx(9.40)  # gap-through at bid
    assert stop.r == pytest.approx((9.40 - 10.06) / (10.06 - 9.5))
    tgt = quote_path_fill(_q([*base, (s(30), 11.01, 11.05)]), decision_t=T, stop=9.5, target=11,
                          time_limit_min=60, t_exit=TX, fee_bps=0)
    assert tgt.exit_reason == "target" and tgt.exit == 11
    tim = quote_path_fill(_q([*base, (s(600), 10.2, 10.3), (s(4000), 10.5, 10.6)]),
                          decision_t=T, stop=9.5, target=11, time_limit_min=60, t_exit=TX)
    assert tim.exit_reason == "time" and tim.exit == pytest.approx(10.2)  # last bid <= deadline


def test_quote_trades_path_overrides_proxy():
    q = _q([(s(-5), 9.95, 10.05), (s(1), 9.96, 10.06), (s(30), 9.45, 9.55)])
    trades = pd.DataFrame({"price": [10.0, 9.6]}, index=[s(10), s(31)])
    f = quote_path_fill(q, decision_t=T, stop=9.5, target=11, time_limit_min=60, t_exit=TX,
                        trades=trades)
    assert f.exit_reason == "time"  # bid touched the stop but no trade printed <= 9.5


def test_compare_fill_paths():
    bar = pd.Series([0.1, -1.0, 2.0])
    quote = pd.Series([0.2, -1.0, 2.0])
    out = compare_fill_paths(bar, quote)
    assert out["n"] == 3 and out["passed"] and out["mean_diff_r"] < 0
    assert not compare_fill_paths(quote, bar)["passed"]
    assert compare_fill_paths(pd.Series(dtype=float), pd.Series(dtype=float))["n"] == 0


def test_bar_path_conservative_on_synthetic_quotes(sess, bars):
    df = label_name_day(bars, sess, "X", 0.6).head(40)
    q = quotes_from_bars(bars, float(df["spread_frac"].median()))
    bar_r, quote_r = {}, {}
    for i, row in df.iterrows():
        f = quote_path_fill(q, decision_t=row["entry_time"], stop=row["stop"],
                            target=row["target"], time_limit_min=60, t_exit=sess.t_exit)
        if f.filled:
            bar_r[i], quote_r[i] = row["r"], f.r
    out = compare_fill_paths(pd.Series(bar_r), pd.Series(quote_r))
    assert out["n"] >= 20 and out["passed"]


# --- holdout seal ---------------------------------------------------------------------


def test_holdout_seal_open_once(tmp_path):
    days = list(pd.bdate_range("2024-01-01", periods=5))
    seal = HoldoutSeal(tmp_path / "seal.json")
    seal.seal(days)
    with pytest.raises(RuntimeError, match="changed"):
        seal.seal(days[:-1])
    seal.open(days)
    with pytest.raises(RuntimeError, match="already opened"):
        seal.open(days)


# --- universe / sorts ------------------------------------------------------------------


def test_select_in_play_vectorized_matches_rule():
    rng = np.random.default_rng(1)
    n = 400
    t = pd.DataFrame({"symbol": [f"S{i}" for i in range(n)], "prior_close": rng.uniform(1, 50, n),
                      "rvol5": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0, 8, n)),
                      "gap": rng.normal(0, 0.05, n)})
    got = select_in_play(t, PARAMS)
    ref = t[(t["prior_close"] >= PARAMS.min_price)
            & t.apply(lambda r: is_in_play(r["rvol5"], r["gap"], PARAMS), axis=1)]
    ref = ref.sort_values("rvol5", ascending=False).head(PARAMS.n_max_names)
    assert list(got["symbol"]) == list(ref["symbol"])


def test_sort_report_alpha_widens_ci():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"day": np.repeat(np.arange(60), 20), "x": rng.normal(size=1200),
                       "r": rng.normal(size=1200)})
    a = sort_report(df, "x", n_boot=400, alpha=0.05)
    b = sort_report(df, "x", n_boot=400, alpha=0.05 / 16)
    assert b["spread_ci"][0] < a["spread_ci"][0] and b["spread_ci"][1] > a["spread_ci"][1]


# --- synthetic market / orchestrator --------------------------------------------------


def test_synthetic_market_deterministic():
    a = SyntheticMarket("2024-01-02", "2024-02-28", n_symbols=6, seed=4)
    b = SyntheticMarket("2024-01-02", "2024-02-28", n_symbols=6, seed=4)
    d = a.sessions()[10]
    pd.testing.assert_frame_equal(a.day_table(d), b.day_table(d))
    pd.testing.assert_frame_equal(a.minute_bars("SYN002", d), b.minute_bars("SYN002", d))
    assert a.prior_daily_atr14("SYN002", d) > 0
