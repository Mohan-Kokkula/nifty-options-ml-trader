"""DD Nifty: parity with the TradingView backtest, engine rules, paper loop."""

import importlib.util
import sys
import types
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from scalp.config import ScalpConfig
from scalp.dd_nifty import BAR, DDEngine, build_dd_frame, replay
from scalp.run_dd import DDLoop

FIXTURE = Path(__file__).parent / "fixtures" / "nifty_5m_2026-11-24_2026-12-23.csv"

# Pine strategy "DD entry-candle stop" on NSE:NIFTY 5m, December 2026
PINE = [
    ("2026-12-02 09:15", 25700.0, 25612.35, "ST", "12:40"),
    ("2026-12-03 09:15", 25776.5, 25754.65, "SL", "09:20"),
    ("2026-12-08 09:15", 25911.25, 26028.15, "ST", "12:00"),
    ("2026-12-10 13:55", 25766.55, 25739.2, "EOD", "15:10"),
    ("2026-12-11 14:10", 25936.85, 25923.15, "SL", "14:25"),
    ("2026-12-16 09:20", 25817.9, 25657.0, "EOD", "15:10"),
    ("2026-12-17 09:15", 25530.65, 25585.95, "SL", "10:35"),
    ("2026-12-21 09:15", 25626.1, 25544.1, "EOD", "15:10"),
    ("2026-12-22 09:25", 25465.5, 25343.65, "ST", "13:45"),
]

# same, stop at the R1/S1 line and the previous candle: (stop, exit, reason, exit time)
PINE_LINE = [
    (25995.80, 25612.35, "ST", "12:40"), (25588.45, 25655.25, "ST", "09:45"),
    (25833.40, 26028.15, "ST", "12:00"), (25820.62, 25739.20, "EOD", "15:10"),
    (25915.75, 25915.75, "SL", "14:25"), (25880.40, 25657.00, "EOD", "15:10"),
    (25657.85, 25593.15, "ST", "10:40"), (25819.60, 25544.10, "EOD", "15:10"),
    (25511.90, 25343.65, "ST", "13:45"),
]


@pytest.fixture(scope="module")
def bars():
    return pd.read_csv(FIXTURE, parse_dates=["datetime"], index_col="datetime")


def _cfg(tmp_path):
    return replace(ScalpConfig(), lots=1, itm_offset=200, journal_path=str(tmp_path))


def test_december_trades_match_tradingview(bars):
    t = replay(bars)
    t = t[t.entry_time >= "2026-12-01"]
    got = [(x.entry_time.strftime("%Y-%m-%d %H:%M"), x.entry, x.exit, x.reason,
            x.exit_time.strftime("%H:%M")) for x in t.itertuples()]
    assert got == PINE


def test_line_stop_matches_tradingview(bars):
    t = replay(bars, "line")
    t = t[t.entry_time >= "2026-12-01"]
    got = [(round(x.stop, 2), round(x.exit, 2), x.reason, x.exit_time.strftime("%H:%M"))
           for x in t.itertuples()]
    assert got == PINE_LINE


def test_line_stop_uses_the_furthest_of_line_and_two_candles():
    e = DDEngine(stop="line")
    row = _row(100, 110, 98, 109, signal=1)
    row["line_long"], row["line_short"] = 95.0, 120.0
    e.on_bar(pd.Timestamp("2026-12-01 10:00"), row)
    assert e.position.stop == 95.0
    with pytest.raises(ValueError):
        DDEngine(stop="trail")


def test_23_dec_has_no_signal(bars):
    f = build_dd_frame(bars)
    assert (f.loc["2026-12-23", "signal"] == 0).all()


def test_no_pivots_from_a_cut_off_first_day(bars):
    f = build_dd_frame(bars.loc["2026-12-15 11:00":])
    assert f.loc["2026-12-16", "r1"].isna().all()
    assert f.loc["2026-12-17", "r1"].notna().all()


def _row(o, h, l, c, trend=1, signal=0):
    return pd.Series(dict(open=o, high=h, low=l, close=c, trend=trend, signal=signal,
                          rsi=75.0, st_line=90.0))


def test_stop_is_fixed_gaps_fill_at_open_and_no_same_bar_reentry():
    e, t = DDEngine(), pd.Timestamp("2026-12-01 10:00")
    assert e.on_bar(t, _row(100, 110, 98, 109, signal=1))[0].kind == "ENTRY"
    assert e.on_bar(t + BAR, _row(109, 130, 105, 128)) == []
    assert e.position.stop == 98                               # not trailed
    ev = e.on_bar(t + 2 * BAR, _row(95, 120, 94, 119, signal=1))
    assert [(x.kind, x.price, x.reason) for x in ev] == [("EXIT", 95.0, "SL")]
    assert e.on_bar(t + 3 * BAR, _row(119, 125, 118, 124, signal=1))[0].kind == "ENTRY"


def test_intrabar_stop_blocks_entry_when_that_bar_closes():
    e, t = DDEngine(), pd.Timestamp("2026-12-01 10:00")
    e.on_bar(t, _row(100, 110, 98, 109, signal=1))
    assert e.check_price(t + BAR, 109, 110, 97)[0].reason == "SL"
    assert e.on_bar(t + BAR, _row(109, 125, 97, 124, signal=1)) == []


def test_no_entry_after_1500():
    e = DDEngine()
    assert e.on_bar(pd.Timestamp("2026-12-01 15:00"), _row(100, 110, 98, 109, signal=1)) == []
    assert e.on_bar(pd.Timestamp("2026-12-01 14:55"), _row(100, 110, 98, 109, signal=1))


class FakeKotak:
    """Quotes only. Any order attempt fails the test."""
    ltp = 250.0

    def _get_spot_price(self):
        return 25465.5

    def get_option_quote(self, und, expiry, strike, opt):
        return {"symbol": f"NIFTY{strike}{opt}", "ltp": self.ltp}

    def __getattr__(self, name):
        raise AssertionError(f"paper loop called {name}")


def _walk(loop, bars, start, end, secs=5):
    for now in pd.date_range(start, end, freq="5min"):
        loop.step(bars[bars.index < now], now + pd.Timedelta(seconds=secs))


@pytest.fixture(autouse=True)
def _expiry(monkeypatch):
    from scalp.executor import ScalpExecutor
    monkeypatch.setattr(ScalpExecutor, "_expiry", lambda self: "29DEC26")


def test_loop_trades_22_dec_on_paper_with_real_quotes(bars, tmp_path):
    k = FakeKotak()
    loop = DDLoop(_cfg(tmp_path), k, state_path=str(tmp_path / "s.json"))
    _walk(loop, bars, "2026-12-22 09:20", "2026-12-22 13:45")
    assert not loop.flat
    k.ltp = 330.0
    _walk(loop, bars, "2026-12-22 13:50", "2026-12-22 15:15")
    assert loop.flat
    for name in ("dd_stop", "dd_line", "dd_nostop"):
        j = pd.read_csv(tmp_path / f"{name}_journal.csv")
        assert list(j.kind) == ["ENTRY", "EXIT"] and set(j["mode"]) == {"PAPER"}
        assert list(j.premium) == [250.0, 330.0]
        assert j.symbol[0] == "NIFTY25650PE" and j.reason[1] == "ST"
        assert j.detail[1] == "pnl~5200"                     # 80 x 65


def test_books_differ_on_17_dec(bars, tmp_path):
    loop = DDLoop(_cfg(tmp_path), FakeKotak(), state_path=str(tmp_path / "s.json"))
    _walk(loop, bars, "2026-12-17 09:20", "2026-12-17 15:15")
    assert [b.engine.trades[0]["reason"] for b in loop.books] == ["SL", "ST", "ST"]


def test_restart_resumes_the_open_trade(bars, tmp_path):
    args = dict(state_path=str(tmp_path / "s.json"))
    _walk(DDLoop(_cfg(tmp_path), FakeKotak(), **args), bars, "2026-12-22 09:20", "2026-12-22 11:00")
    again = DDLoop(_cfg(tmp_path), FakeKotak(), **args)
    _walk(again, bars, "2026-12-22 11:20", "2026-12-22 15:15")
    j = pd.read_csv(tmp_path / "dd_stop_journal.csv")
    assert list(j.kind) == ["ENTRY", "EXIT"] and again.flat


def test_exit_missed_while_off_is_closed_late(bars, tmp_path):
    args = dict(state_path=str(tmp_path / "s.json"))
    _walk(DDLoop(_cfg(tmp_path), FakeKotak(), **args), bars, "2026-12-22 09:20", "2026-12-22 11:00")
    again = DDLoop(_cfg(tmp_path), FakeKotak(), **args)
    _walk(again, bars, "2026-12-22 14:30", "2026-12-22 14:35")
    assert again.flat
    assert pd.read_csv(tmp_path / "dd_stop_journal.csv").reason[1] == "CLOSED-LATE"


def test_late_start_or_late_data_does_not_enter(bars, tmp_path):
    loop = DDLoop(_cfg(tmp_path), FakeKotak(), state_path=str(tmp_path / "s.json"))
    _walk(loop, bars, "2026-12-22 10:30", "2026-12-22 11:00")
    late = DDLoop(_cfg(tmp_path), FakeKotak(), state_path=str(tmp_path / "s2.json"))
    _walk(late, bars, "2026-12-22 09:20", "2026-12-22 11:00", secs=200)
    assert loop.flat and late.flat


@pytest.mark.parametrize("value,bad", [("", True), ("22DEC26", True), ("29DEC26", False)])
def test_old_or_missing_expiry_is_reported(monkeypatch, value, bad):
    # load the file on its own: importing the core package needs the Kotak SDK
    spec = importlib.util.spec_from_file_location(
        "core.expiry_utils", Path(__file__).parent.parent / "core" / "expiry_utils.py")
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    monkeypatch.setitem(sys.modules, "core", types.ModuleType("core"))
    monkeypatch.setitem(sys.modules, "core.expiry_utils", eu)
    from scalp.run_dd import expiry_problem
    monkeypatch.setenv("NIFTY_EXPIRY", value)
    assert bool(expiry_problem(pd.Timestamp("2026-12-24").date())) is bad
