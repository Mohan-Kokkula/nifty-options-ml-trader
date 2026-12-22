"""Tests for the GRP scalper: indicator maths, rules engine, paper executor."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scalp.config import ScalpConfig
from scalp.executor import ScalpExecutor
from scalp.grp_indicator import (add_fvg_columns, add_trend_columns, block_start,
                                 compute_block_levels)
from scalp.rules import SHORT, GRPScalpEngine

FIXTURE = Path(__file__).parent / "fixtures" / "gift_nifty_1m_2026-12-16_1215_1315.csv"


# ── indicator ──────────────────────────────────────────────────────────

def test_blocks_start_at_quarter_past():
    idx = pd.DatetimeIndex(["2026-12-17 09:14", "2026-12-17 09:15", "2026-12-17 10:14",
                            "2026-12-17 10:15", "2026-12-17 06:30"])
    got = [str(t.time()) for t in block_start(idx)]
    assert got == ["08:15:00", "09:15:00", "09:15:00", "10:15:00", "06:15:00"]


def test_levels_match_tradingview_pine_output():
    """16 Dec 2026 13:15 block, values from the Pine rebuild on NSEIX:NIFTY1!.
    seed_ha = the 12:15 block's HA open/close from the same Pine run."""
    df = pd.read_csv(FIXTURE, parse_dates=["datetime"], index_col="datetime")
    lv = compute_block_levels(df, seed_ha=(25846.197100242352, 25791.625))
    row = lv.loc[pd.Timestamp("2026-12-16 13:15")]
    assert row.r_near == pytest.approx(25818.911050121176, abs=1e-6)
    assert row.r_far == pytest.approx(25832.234554035476, abs=1e-6)
    assert row.cpr_lo == pytest.approx(25762.455525060588, abs=1e-6)
    assert row.cpr_hi == pytest.approx(25776.00485107513, abs=1e-6)
    assert row.s_near == pytest.approx(25706.0, abs=1e-6)
    assert row.s_far == pytest.approx(25692.676496, abs=1e-5)


def test_cpr_override_pins_chart_values():
    df = pd.read_csv(FIXTURE, parse_dates=["datetime"], index_col="datetime")
    blk = pd.Timestamp("2026-12-16 13:15")
    lv = compute_block_levels(df, seed_ha=(25846.197, 25791.625),
                              cpr_overrides={blk: (25780.0, 25770.0)})
    assert (lv.loc[blk].cpr_lo, lv.loc[blk].cpr_hi) == (25770.0, 25780.0)


def _bars(closes, start="2026-12-17 09:15", spread=2.0):
    idx = pd.date_range(start, periods=len(closes), freq="1min")
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread,
                         "low": np.minimum(o, c) - spread, "close": c}, index=idx)


def test_scalper_trend_flips_on_a_trend_change():
    df = add_trend_columns(_bars(list(np.linspace(1000, 1100, 60)) + list(np.linspace(1100, 980, 60))))
    assert df["st_dir"].iloc[50] == 1
    assert df["st_dir"].iloc[-1] == -1
    flip = df.index[df["st_dir"].diff().fillna(0) != 0]
    assert len(flip) == 1


def test_fvg_detection():
    df = pd.DataFrame({"open": [100, 101, 110, 111], "high": [102, 109, 115, 112],
                       "low": [99, 100, 106, 108], "close": [101, 108, 114, 110]},
                      index=pd.date_range("2026-12-17 09:15", periods=4, freq="1min"))
    out = add_fvg_columns(df, min_size=3)
    assert bool(out["fvg_bull"].iloc[2])                      # 106 > 102 by 4
    assert (out["fvg_lo"].iloc[2], out["fvg_hi"].iloc[2]) == (102, 106)
    assert not out["fvg_bear"].any()


# ── rules engine ───────────────────────────────────────────────────────

LEVELS = dict(block_start=pd.Timestamp("2026-12-17 09:15"), r_far=1160.0, r_near=1150.0,
              cpr_hi=1090.0, cpr_lo=1080.0, cpr_mid=1085.0, s_near=990.0, s_far=980.0,
              r_next=1200.0, s_next=930.0, range=170.0)


def _row(o, h, l, c, st=1, boi=1, bull=False, bear=False, **lv):
    d = dict(LEVELS)
    d.update(lv)
    d.update(open=o, high=h, low=l, close=c, st_dir=st, boi_dir=boi, fvg_bull=bull, fvg_bear=bear)
    return pd.Series(d)


def _cfg(**kw):
    base = ScalpConfig(lots=2, entry_mode="bounce_close", journal_path="/tmp/scalp_test_journal.csv")
    return replace(base, **kw)


def _feed(engine, rows, start="2026-12-17 09:30"):
    out = []
    for i, r in enumerate(rows):
        out += engine.on_bar(pd.Timestamp(start) + pd.Timedelta(minutes=i), r)
    return out


def test_long_from_support_books_half_at_cpr_then_exits_on_ribbon():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [
        _row(1000, 1001, 985, 988, st=1),          # touch support
        _row(988, 996, 987, 995, st=1),            # green bounce close above 990 -> ENTRY 995
        _row(995, 1040, 994, 1035, st=1),
        _row(1035, 1082, 1030, 1078, st=1),        # touches CPR low 1080 -> T1 half
        _row(1078, 1085, 1070, 1072, st=-1),       # ribbon flips -> exit rest
    ])
    kinds = [(e.kind, e.reason, e.lots) for e in ev]
    assert kinds[0] == ("ENTRY", "ribbon", 2)
    assert ev[0].price == 995 and ev[0].detail["stop"] == 960 and ev[0].detail["t1"] == 1080
    assert ("EXIT", "T1", 1) in kinds
    assert ("EXIT", "RIBBON", 1) in kinds
    # that same red candle was also a valid CPR rejection from below -> new short
    assert ev[-1].kind == "ENTRY" and ev[-1].setup == "SHORT_CPR"
    pos = eng.closed[0]
    assert pos.realized_pts == pytest.approx((1080 - 995) + (1072 - 995))


def test_stop_is_20_below_support_lower_line():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [
        _row(1000, 1001, 985, 988),
        _row(988, 996, 987, 995),                  # ENTRY 995, stop 960
        _row(995, 996, 955, 958),                  # breaks 960 -> SL
    ])
    assert ev[-1].kind == "EXIT" and ev[-1].reason == "SL" and ev[-1].price == 960
    assert eng.closed[0].realized_pts == pytest.approx((960 - 995) * 2)


def test_skips_when_target_is_less_than_1_5_x_risk():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [
        _row(1000, 1001, 985, 988, cpr_lo=1030.0, cpr_mid=1035.0, cpr_hi=1040.0),
        _row(988, 996, 987, 995, cpr_lo=1030.0, cpr_mid=1035.0, cpr_hi=1040.0),  # RR 35/35 = 1.0
    ])
    assert not any(e.kind == "ENTRY" for e in ev)


def test_counter_ribbon_entry_is_half_size_and_adds_when_ribbon_turns():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [
        _row(1000, 1001, 985, 988, st=-1),
        _row(988, 996, 987, 995, st=-1),           # early entry, 1 lot
        _row(995, 1005, 994, 1003, st=1),          # ribbon agrees -> ADD 1
    ])
    assert (ev[0].kind, ev[0].lots, ev[0].reason) == ("ENTRY", 1, "zone-early")
    assert (ev[1].kind, ev[1].lots) == ("ADD", 1)
    assert eng.position.avg_price == pytest.approx((995 + 1003) / 2)


def test_short_from_cpr_targets_support():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [
        _row(1060, 1070, 1058, 1068, st=-1),
        _row(1068, 1086, 1066, 1083, st=-1),       # rally from below touches CPR
        _row(1083, 1084, 1070, 1072, st=-1),       # red close below CPR low -> SHORT 1072
        _row(1072, 1073, 1020, 1025, st=-1),
        _row(1025, 1026, 988, 992, st=-1),         # touches support top 990 -> T1
    ])
    entry = next(e for e in ev if e.kind == "ENTRY")
    assert entry.setup == "SHORT_CPR" and entry.side == SHORT
    assert entry.detail["stop"] == 1110 and entry.detail["t1"] == 990
    assert any(e.kind == "EXIT" and e.reason == "T1" for e in ev)


def test_setup_can_fire_again_after_cooldown():
    eng = GRPScalpEngine(_cfg())
    _feed(eng, [
        _row(1000, 1001, 985, 988), _row(988, 996, 987, 995),      # entry
        _row(995, 996, 955, 958),                                  # stopped
        _row(958, 959, 957, 958), _row(958, 959, 957, 958), _row(958, 959, 957, 958),  # cooldown
        _row(958, 989, 965, 988), _row(988, 996, 987, 995),        # same setup again
    ])
    assert len(eng.closed) == 1 and eng.position is not None


def test_one_signal_per_setup_per_block_when_enabled():
    eng = GRPScalpEngine(_cfg(one_signal_per_setup_per_block=True))
    _feed(eng, [
        _row(1000, 1001, 985, 988), _row(988, 996, 987, 995),      # entry
        _row(995, 996, 955, 958),                                  # stopped
        _row(958, 989, 957, 988), _row(988, 996, 987, 995),        # same setup again
        _row(995, 997, 990, 996), _row(996, 997, 990, 996),
        _row(996, 997, 985, 988), _row(988, 996, 987, 995),
    ])
    assert len(eng.closed) == 1 and eng.position is None


def test_square_off_closes_position():
    eng = GRPScalpEngine(_cfg())
    _feed(eng, [_row(1000, 1001, 985, 988), _row(988, 996, 987, 995)], start="2026-12-17 14:58")
    assert eng.position is not None
    ev = eng.on_bar(pd.Timestamp("2026-12-17 15:15"), _row(995, 1000, 993, 998))
    assert ev[-1].reason == "EOD" and eng.position is None


def test_zone_touch_mode_fills_at_the_zone():
    eng = GRPScalpEngine(_cfg(entry_mode="zone_touch"))
    ev = _feed(eng, [_row(1000, 1001, 985, 988)])
    assert ev[0].kind == "ENTRY" and ev[0].price == 990


def test_entries_only_inside_window():
    eng = GRPScalpEngine(_cfg())
    ev = _feed(eng, [_row(1000, 1001, 985, 988), _row(988, 996, 987, 995)], start="2026-12-17 09:16")
    assert not any(e.kind == "ENTRY" for e in ev)


# ── executor (paper) ───────────────────────────────────────────────────

def test_paper_executor_journals_without_a_broker(tmp_path):
    cfg = _cfg(journal_path=str(tmp_path / "j.csv"))
    exe = ScalpExecutor(cfg, live=False)
    eng = GRPScalpEngine(cfg)
    exe._expiry = lambda: "23DEC26"
    for ev in _feed(eng, [_row(1000, 1001, 985, 988), _row(988, 996, 987, 995),
                          _row(995, 996, 955, 958)]):
        assert exe.handle(ev)
    text = (tmp_path / "j.csv").read_text()
    assert "ENTRY" in text and "EXIT" in text and "PAPER" in text
    assert exe.legs == {}


def test_live_mode_requires_a_client():
    with pytest.raises(ValueError):
        ScalpExecutor(_cfg(), live=True, client=None)


# ── regression on real bars: 17 Dec 2026 morning, NSEIX:NIFTY1! ────────

TODAY = Path(__file__).parent / "fixtures" / "gift_nifty_1m_2026-12-17_0715_1059.csv"
SEED_17 = (25683.315605713655, 25659.25)      # 06:15 block HA from the Pine run


def test_17dec_levels_match_pine():
    from scalp.grp_indicator import compute_block_levels as cbl
    df = pd.read_csv(TODAY, parse_dates=["datetime"], index_col="datetime")
    lv = cbl(df, seed_ha=SEED_17)
    b9 = lv.loc[pd.Timestamp("2026-12-17 09:15")]
    assert b9.s_near == pytest.approx(25554.5)
    assert b9.s_far == pytest.approx(25543.509314631447, abs=1e-6)
    assert b9.cpr_lo == pytest.approx(25601.070700714205, abs=1e-6)
    assert b9.cpr_hi == pytest.approx(25612.247668885615, abs=1e-6)
    assert b9.r_near == pytest.approx(25647.641401428413, abs=1e-6)
    b10 = lv.loc[pd.Timestamp("2026-12-17 10:15")]
    assert b10.cpr_lo == pytest.approx(25566.035350357102, abs=1e-6)
    assert b10.s_near == pytest.approx(25503.0)


def test_17dec_morning_trades():
    from scalp.grp_indicator import build_frame
    df = pd.read_csv(TODAY, parse_dates=["datetime"], index_col="datetime")
    cfg = ScalpConfig(journal_path="/tmp/scalp_test_journal.csv")      # zone_touch default
    eng = GRPScalpEngine(cfg)
    for ts, row in build_frame(df, seed_ha=SEED_17).iterrows():
        eng.on_bar(ts, row)
    first, second = eng.closed[0], eng.closed[1]
    # 09:20 long at Golden Support, ribbon still red -> half size, booked at CPR
    assert (first.plan.setup, first.entry_time.strftime("%H:%M"), first.max_lots) == \
        ("LONG_SUPPORT", "09:20", 1)
    assert first.plan.entry == pytest.approx(25554.5)
    assert first.exits[-1][3] == "T1"
    # 09:24 short in the upper half of CPR with the ribbon and a bear FVG
    assert (second.plan.setup, second.entry_time.strftime("%H:%M"), second.max_lots) == \
        ("SHORT_CPR", "09:24", 2)
    assert second.plan.fvg_confirmed and second.plan.ribbon_agrees
    assert [e[3] for e in second.exits] == ["T1", "REVERSAL"]
    assert second.realized_pts > 100


def test_breakeven_stop_ignores_the_bar_that_hit_t1():
    eng = GRPScalpEngine(_cfg())
    _feed(eng, [_row(1000, 1001, 985, 988), _row(988, 996, 987, 995)])   # entry 995, 2 lots
    t = pd.Timestamp("2026-12-17 09:40")
    # forming bar: dipped to 990 (above stop 960), then ran to CPR 1080 -> T1, stop -> 995
    ev = eng.check_price(t, 1081, 990)
    assert [e.reason for e in ev] == ["T1"] and eng.position.stop == 995
    # the same bar closes: its earlier dip to 990 must not trigger the new breakeven stop
    ev = eng.on_bar(t, _row(995, 1081, 990, 1075))
    assert eng.position is not None and not any(e.reason == "BE" for e in ev)
    # a later bar trading back to 995 does
    ev = eng.on_bar(t + pd.Timedelta(minutes=1), _row(1075, 1076, 994, 996))
    assert ev[-1].reason == "BE" and eng.position is None


def test_reprice_entry_reports_rr_at_the_real_price():
    eng = GRPScalpEngine(_cfg(entry_mode="zone_touch"))
    _feed(eng, [_row(1000, 1001, 985, 988)])                # fill at zone 990, stop 960, T1 1080
    assert eng.position.plan.rr == pytest.approx(3.0)
    rr = eng.reprice_entry(1010)                            # real fill 20 pts worse
    assert rr == pytest.approx(70 / 50)
    assert eng.position.avg_price == 1010


# ── GRP sweep-and-reclaim + 1-hour regression filter ───────────────────

def test_regression_slope_matches_least_squares_fit():
    from scalp.grp_indicator import add_regression_slope
    rng = np.random.default_rng(7)
    closes = 1000 + np.cumsum(rng.normal(0, 3, 200))
    out = add_regression_slope(_bars(closes), length=60)
    assert out["lr_slope"].iloc[:59].isna().all()
    for i in (59, 120, 199):
        expected = np.polyfit(np.arange(60), closes[i - 59:i + 1], 1)[0]
        assert out["lr_slope"].iloc[i] == pytest.approx(expected, rel=1e-9)


def _sweep_cfg(**kw):
    base = dict(enable_sweep=True, enable_support_long=False, enable_resistance_short=False,
                enable_cpr_short=False, enable_cpr_hold_long=False, enable_break_retest=False)
    base.update(kw)
    return _cfg(**base)


def test_sweep_long_below_support_exits_on_selling_pressure_after_cpr():
    eng = GRPScalpEngine(_sweep_cfg())
    ev = _feed(eng, [
        _row(1000, 1002, 995, 998, lr_slope=0.5),
        _row(990, 995, 976, 993, lr_slope=0.5),     # wick 4 below s_far 980, close back above,
                                                     # close near high -> buying pressure -> LONG 993
        _row(993, 1060, 992, 1055, lr_slope=0.5),
        _row(1055, 1084, 1050, 1082, lr_slope=0.5),  # trades through CPR low 1080 -> target reached
        _row(1082, 1083, 1068, 1069, lr_slope=0.5),  # selling pressure -> exit all
    ])
    entry = [e for e in ev if e.kind == "ENTRY"]
    exits = [e for e in ev if e.kind == "EXIT"]
    assert entry[0].setup == "SWEEP_LONG" and entry[0].price == 993 and entry[0].lots == 2
    assert entry[0].detail["stop"] == 973 and entry[0].detail["t1"] == 1080
    assert len(exits) == 1 and exits[0].reason == "LEVEL+P" and exits[0].price == 1069
    assert exits[0].lots == 2


def test_sweep_needs_trend_filter_agreement_and_pressure():
    rows = [_row(1000, 1002, 995, 998), _row(990, 995, 976, 993)]
    # regression slope down -> no long
    eng = GRPScalpEngine(_sweep_cfg())
    assert not _feed(eng, [_row(1000, 1002, 995, 998, lr_slope=-0.5),
                           _row(990, 995, 976, 993, lr_slope=-0.5)])
    # no slope yet (warm-up) -> no trade while the filter is on
    eng = GRPScalpEngine(_sweep_cfg())
    assert not _feed(eng, rows)
    # filter off -> long
    eng = GRPScalpEngine(_sweep_cfg(sweep_trend_filter=False))
    assert [e.setup for e in _feed(eng, rows)] == ["SWEEP_LONG"]
    # reclaim candle without buying pressure (closes at its low) -> nothing
    eng = GRPScalpEngine(_sweep_cfg(sweep_trend_filter=False))
    assert not _feed(eng, [_row(1000, 1002, 995, 998), _row(995, 996, 976, 981)])


def test_sweep_level_fires_once_per_block_and_stop_is_wick_minus_3():
    eng = GRPScalpEngine(_sweep_cfg(sweep_trend_filter=False))
    ev = _feed(eng, [
        _row(1000, 1002, 995, 998),
        _row(990, 995, 976, 993),       # LONG 993, stop 973
        _row(993, 994, 970, 972),       # stop
        _row(985, 995, 975, 993),       # same level again in the same block -> no new trade
    ])
    assert [(e.kind, e.setup) for e in ev] == [("ENTRY", "SWEEP_LONG"), ("EXIT", "SWEEP_LONG")]
    assert ev[1].reason == "SL" and ev[1].price == 973


def test_sweep_short_at_cpr_from_below_targets_support():
    eng = GRPScalpEngine(_sweep_cfg(sweep_trend_filter=False))
    ev = _feed(eng, [
        _row(1070, 1076, 1068, 1074, st=-1),
        _row(1074, 1093, 1073, 1076, st=-1),   # wick 3 above CPR high 1090, close back below,
                                               # long upper wick -> SHORT 1076
    ])
    e = [x for x in ev if x.kind == "ENTRY"][0]
    assert e.setup == "SWEEP_SHORT" and e.detail["stop"] == 1096 and e.detail["t1"] == 990


def test_itm_offset_must_be_strike_multiple():
    _cfg(itm_offset=200).validate()
    with pytest.raises(ValueError):
        _cfg(itm_offset=120).validate()
