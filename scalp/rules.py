"""
rules.py -- bar-by-bar GRP scalp engine, shared by the backtest and the live loop.

The engine is fed CLOSED 1-minute bars of GIFT Nifty (with the columns built by
``grp_indicator.build_frame``) and returns Events (ENTRY / ADD / EXIT). It holds
no broker logic: the executor turns Events into orders.

Setups (all levels are the current hourly block's Golden levels):

  LONG_SUPPORT     low touches Golden Support, then a green candle closes back
                   above the zone.        stop = support lower line - 20
                   T1 = CPR low           extend to Resistance if CPR breaks
  SHORT_RESIST     high touches Golden Resistance, red candle closes below it.
                   stop = resistance top + 20,  T1 = CPR high
  SHORT_CPR        rally from below touches CPR, red candle closes below CPR.
                   stop = CPR top + 20,   T1 = Golden Support top
                   extend to the next support if support breaks
  LONG_CPR_HOLD    price above CPR dips into it and a green candle closes back
                   above it, ribbon green.  Half size.  stop = CPR low - 20
                   T1 = Golden Resistance
  BREAK_RETEST     a zone breaks with the ribbon behind it, price retests the
                   zone from the other side and is rejected.
                   stop = zone's other edge + 20, T1 = next level

  SWEEP_LONG/SHORT (off by default, SCALP_ENABLE_SWEEP=true)
                   one 1-min candle wicks >= 2 pts beyond a Golden level and
                   closes back inside, and is a pressure candle the trade's way:
                     long:  bottom of Golden Support, or CPR low coming from above
                     short: top of Golden Resistance, or CPR high coming from below
                   Each level fires once per block (a close through it also
                   uses it up). Trend filter: longs only while the 60-bar
                   regression slope is up, shorts only while it is down.
                   stop = sweep wick -/+ 3, max risk 40. Target level = next
                   GRP level >= 10 pts away (CPR, then the zone, then next).
                   Exit: no T1 split -- once price has reached the target
                   level, the whole position leaves on the first opposite
                   pressure candle close; else stop or EOD.
                   Backtest (Pine, 1-min GIFT, 1.75 pts costs): Sep-Oct 2026
                   11 trades +15.2 pts/trade, Nov-Dec 14 trades +16.1.

Filters: T1 >= min_rr x risk, risk <= max_risk_pts, one entry per setup per
block, max trades per day, cooldown after a stop, daily loss cap (points).
Zone entries taken against the ribbon are half size; the other half is added
when the ribbon turns the trade's way (before T1).

Exits: hard stop (intrabar), half booked at the first touch of T1 (whole
position if it is one lot), then the rest leaves on a reversal candle or a
ribbon flip, or at T2 once the extension trigger has closed beyond with the
ribbon. Stop moves to entry after T1 (configurable). Everything is squared off
at the square-off time.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from scalp.config import ScalpConfig

LONG, SHORT = 1, -1

ZONE_SETUPS = {"LONG_SUPPORT", "SHORT_RESIST", "SHORT_CPR"}
SWEEP_SETUPS = {"SWEEP_LONG", "SWEEP_SHORT"}


def pressure(row) -> tuple[bool, bool]:
    """(buying pressure, selling pressure) for one candle: a close near the
    high with a long lower wick (or a strong green body), and the mirror."""
    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    rng = max(h - l, 0.5)
    clv = (2 * c - h - l) / rng
    low_wick = (min(o, c) - l) / rng
    up_wick = (h - max(o, c)) / rng
    buy = (clv >= 0.3 and low_wick >= 0.4) or (c > o and clv >= 0.6)
    sell = (clv <= -0.3 and up_wick >= 0.4) or (c < o and clv <= -0.6)
    return bool(buy), bool(sell)


@dataclass
class Event:
    kind: str                 # ENTRY | ADD | EXIT
    time: pd.Timestamp
    position_id: int
    side: int
    setup: str
    lots: int
    price: float
    reason: str = ""
    final: bool = False       # EXIT that flattens the position
    detail: dict = field(default_factory=dict)


@dataclass
class Plan:
    setup: str
    side: int
    entry: float
    stop: float
    t1: float
    ext_trigger: float
    t2: float
    lots: int
    ribbon_agrees: bool
    fvg_confirmed: bool
    boi_agrees: bool
    exit_style: str = "t1_split"   # "t1_split" | "level_pressure" (sweep)

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def rr(self) -> float:
        return abs(self.t1 - self.entry) / self.risk if self.risk else 0.0


@dataclass
class Position:
    id: int
    plan: Plan
    entry_time: pd.Timestamp
    block_start: pd.Timestamp
    avg_price: float
    lots_open: int
    lots_target: int
    stop: float
    t1_done: bool = False
    extended: bool = False
    added: bool = False
    realized_pts: float = 0.0       # sum(side * (exit - entry) * lots)
    stop_moved_bar: Optional[pd.Timestamp] = None
    reached: bool = False           # level_pressure: target level has traded
    max_lots: int = 0
    exits: list = field(default_factory=list)

    @property
    def side(self) -> int:
        return self.plan.side


@dataclass
class _Touch:
    bar: int
    prev_close: float


class GRPScalpEngine:
    """Feed closed bars with ``on_bar``; optionally feed live prices with
    ``check_price`` between bars so stops and targets fire intrabar."""

    def __init__(self, cfg: ScalpConfig):
        self.cfg = cfg
        self._ids = itertools.count(1)
        self.position: Optional[Position] = None
        self.closed: list[Position] = []
        self.n = 0
        self.day: Optional[pd.Timestamp] = None
        self.trades_today = 0
        self.day_pts = 0.0
        self.cooldown_until = -1
        self.used: set[tuple] = set()
        self.touch: dict[str, _Touch] = {}
        self.broken: dict[str, pd.Timestamp] = {}
        self.prev: Optional[pd.Series] = None
        self.prev2: Optional[pd.Series] = None
        self.recent_fvg: list[tuple[int, int]] = []   # (bar, +1 bull / -1 bear)
        self.sweep_block = None
        self.sweep_live = {"sup": True, "res": True, "cpr_l": True, "cpr_s": True}
        self.sweep_sig = 0                             # this bar: +1 long / -1 short / 0

    # ── public API ──────────────────────────────────────────────────────

    def on_bar(self, ts: pd.Timestamp, row: pd.Series) -> list[Event]:
        """Process one CLOSED bar. Returns the Events it produced, in order."""
        self.n += 1
        self._roll_day(ts)
        events: list[Event] = []

        if self.position is not None:
            events += self._check_range(ts, row["high"], row["low"])
        if self.position is not None:
            events += self._manage_on_close(ts, row)
        if self.position is not None and ts.time() >= self.cfg.square_off:
            events += self._exit_all(ts, row["close"], "EOD")

        self._remember(row)
        if self.position is None and self._entries_allowed(ts, row):
            plan = self._best_plan(row)
            if plan is not None:
                events += self._open(ts, row, plan)
                if self.position is not None and self.cfg.entry_mode == "zone_touch":
                    # the zone fill happened inside this bar: honour a same-bar stop
                    events += self._check_range(ts, row["high"], row["low"], stop_only=True)

        self.prev2 = self.prev
        self.prev = row
        return events

    def check_price(self, ts: pd.Timestamp, high: float, low: float) -> list[Event]:
        """Intrabar update for the live loop (forming bar's high/low so far)."""
        if self.position is None:
            return []
        return self._check_range(ts, high, low)

    def reprice_entry(self, price: float) -> float:
        """Live fills happen after the signal bar closes, not at the zone.
        Move the open position's entry to the real price; returns the new T1/risk."""
        pos = self.position
        if pos is None:
            return 0.0
        risk = pos.side * (price - pos.stop)
        reward = pos.side * (pos.plan.t1 - price)
        pos.avg_price = float(price)
        pos.plan.entry = float(price)
        return reward / risk if risk > 0 and reward > 0 else 0.0

    def abandon(self) -> None:
        """Drop the open position without exit events -- its ENTRY order never
        filled. The setup stays used for the block (no immediate re-signal);
        the trade does not count towards the daily cap."""
        if self.position is not None:
            self.trades_today = max(0, self.trades_today - 1)
        self.position = None

    def force_exit(self, ts: pd.Timestamp, price: float, reason: str) -> list[Event]:
        if self.position is None:
            return []
        return self._exit_all(ts, price, reason)

    # ── bookkeeping ─────────────────────────────────────────────────────

    def _roll_day(self, ts: pd.Timestamp) -> None:
        d = ts.normalize()
        if self.day is None or d != self.day:
            self.day = d
            self.trades_today = 0
            self.day_pts = 0.0
            self.used.clear()
            self.touch.clear()
            self.broken.clear()
            self.recent_fvg.clear()

    def _entries_allowed(self, ts: pd.Timestamp, row: pd.Series) -> bool:
        c = self.cfg
        t = ts.time()
        if not (c.entry_start <= t <= c.entry_end):
            return False
        if self.trades_today >= c.max_trades_per_day:
            return False
        if self.day_pts <= -c.max_daily_loss_pts:
            return False
        if self.n <= self.cooldown_until:
            return False
        return not pd.isna(row.get("s_near"))

    def _remember(self, row: pd.Series) -> None:
        """Track zone touches, breaks, sweeps and recent FVGs for the current block."""
        self.sweep_sig = 0
        if pd.isna(row.get("s_near")):
            return
        self._detect_sweep(row)
        buf = self.cfg.stop_buffer
        blk = row["block_start"]
        prev_close = self.prev["close"] if self.prev is not None else row["open"]
        h, l, c, st = row["high"], row["low"], row["close"], int(row["st_dir"])

        suffix = f"|{blk}"
        self.touch = {k: v for k, v in self.touch.items() if k.endswith(suffix)}

        def mark(name: str) -> None:
            self.touch[f"{name}|{blk}"] = _Touch(self.n, prev_close)

        if row["s_far"] - buf < l <= row["s_near"]:
            mark("support")
        if row["r_near"] <= h < row["r_far"] + buf:
            mark("resistance")
        if h >= row["cpr_lo"] and h < row["cpr_hi"] + buf and prev_close < row["cpr_lo"]:
            mark("cpr_from_below")
        if l <= row["cpr_hi"] and l > row["cpr_lo"] - buf and prev_close > row["cpr_hi"]:
            mark("cpr_from_above")
        if c < row["s_far"] and st == SHORT:
            self.broken.setdefault(f"support|{blk}", blk)
        if c > row["r_far"] and st == LONG:
            self.broken.setdefault(f"resistance|{blk}", blk)

        if bool(row.get("fvg_bull", False)):
            self.recent_fvg.append((self.n, LONG))
        if bool(row.get("fvg_bear", False)):
            self.recent_fvg.append((self.n, SHORT))
        horizon = self.n - self.cfg.fvg_lookback
        self.recent_fvg = [f for f in self.recent_fvg if f[0] > horizon]

    def _detect_sweep(self, row: pd.Series) -> None:
        """Mark a sweep-and-reclaim of a Golden level on this bar (one per level
        per block; a close through the zone edge also uses it up). Runs on
        every bar, in or out of a trade, exactly like the backtested Pine."""
        blk = row["block_start"]
        if blk != self.sweep_block:
            self.sweep_block = blk
            self.sweep_live = {"sup": True, "res": True, "cpr_l": True, "cpr_s": True}
        live, w = self.sweep_live, self.cfg.sweep_min_wick
        h, l, c = row["high"], row["low"], row["close"]
        closes = [r["close"] for r in (self.prev, self.prev2) if r is not None]
        from_above = any(x > row["cpr_hi"] for x in closes)
        from_below = any(x < row["cpr_lo"] for x in closes)
        long_sig = short_sig = False
        if live["sup"]:
            if l <= row["s_far"] - w and c > row["s_far"]:
                long_sig, live["sup"] = True, False
            elif c < row["s_far"]:
                live["sup"] = False
        if live["res"]:
            if h >= row["r_far"] + w and c < row["r_far"]:
                short_sig, live["res"] = True, False
            elif c > row["r_far"]:
                live["res"] = False
        if live["cpr_l"] and from_above and l <= row["cpr_lo"] - w and c > row["cpr_lo"]:
            long_sig, live["cpr_l"] = True, False
        if live["cpr_s"] and from_below and h >= row["cpr_hi"] + w and c < row["cpr_hi"]:
            short_sig, live["cpr_s"] = True, False
        self.sweep_sig = LONG if long_sig else SHORT if short_sig else 0

    def _sweep_plan(self, row: pd.Series) -> Optional[Plan]:
        c = self.cfg
        side = self.sweep_sig
        buy_p, sell_p = pressure(row)
        if side == LONG and not buy_p or side == SHORT and not sell_p:
            return None
        if c.sweep_trend_filter:
            slope = row.get("lr_slope", float("nan"))
            if pd.isna(slope) or (1 if slope > 0 else -1) != side:
                return None
        cl = float(row["close"])
        if side == LONG:
            stop = row["low"] - c.sweep_stop_pad
            ladder = (row["cpr_lo"], row["r_near"], row["r_next"])
            target = next((x for x in ladder if not pd.isna(x) and x >= cl + 10), None)
        else:
            stop = row["high"] + c.sweep_stop_pad
            ladder = (row["cpr_hi"], row["s_near"], row["s_next"])
            target = next((x for x in ladder if not pd.isna(x) and x <= cl - 10), None)
        if target is None:
            return None
        return Plan(setup="SWEEP_LONG" if side == LONG else "SWEEP_SHORT", side=side,
                    entry=cl, stop=float(stop), t1=float(target), ext_trigger=float(target),
                    t2=float(target), lots=c.lots, ribbon_agrees=int(row["st_dir"]) == side,
                    fvg_confirmed=any(d == side for _, d in self.recent_fvg),
                    boi_agrees=int(row["boi_dir"]) == side, exit_style="level_pressure")

    def _touched(self, name: str, blk) -> Optional[_Touch]:
        t = self.touch.get(f"{name}|{blk}")
        if t and self.n - t.bar <= self.cfg.touch_lookback:
            return t
        return None

    # ── signal generation ───────────────────────────────────────────────

    def _best_plan(self, row: pd.Series) -> Optional[Plan]:
        plans = [p for p in self._candidates(row) if p is not None]
        plans = [p for p in plans if self._passes_filters(p, row["block_start"])]
        if not plans:
            return None
        return max(plans, key=lambda p: p.rr)

    def _candidates(self, row: pd.Series) -> list[Optional[Plan]]:
        c = self.cfg
        buf = c.stop_buffer
        blk = row["block_start"]
        o, h, l, cl = row["open"], row["high"], row["low"], row["close"]
        green, red = cl > o, cl < o
        zone = c.entry_mode == "zone_touch"
        out: list[Optional[Plan]] = []

        if c.enable_sweep and self.sweep_sig:
            out.append(self._sweep_plan(row))

        if c.enable_support_long and self._touched("support", blk):
            if zone and l <= row["s_near"]:
                out.append(self._plan(row, "LONG_SUPPORT", LONG, min(o, row["s_near"]),
                                      row["s_far"] - buf, row["cpr_lo"], row["cpr_hi"], row["r_near"]))
            elif not zone and green and cl > row["s_near"] and cl < row["cpr_lo"]:
                out.append(self._plan(row, "LONG_SUPPORT", LONG, cl,
                                      row["s_far"] - buf, row["cpr_lo"], row["cpr_hi"], row["r_near"]))

        if c.enable_resistance_short and self._touched("resistance", blk):
            if zone and h >= row["r_near"]:
                out.append(self._plan(row, "SHORT_RESIST", SHORT, max(o, row["r_near"]),
                                      row["r_far"] + buf, row["cpr_hi"], row["cpr_lo"], row["s_near"]))
            elif not zone and red and cl < row["r_near"] and cl > row["cpr_hi"]:
                out.append(self._plan(row, "SHORT_RESIST", SHORT, cl,
                                      row["r_far"] + buf, row["cpr_hi"], row["cpr_lo"], row["s_near"]))

        if c.enable_cpr_short and self._touched("cpr_from_below", blk):
            if zone and h >= row["cpr_mid"]:
                out.append(self._plan(row, "SHORT_CPR", SHORT, max(o, row["cpr_mid"]),
                                      row["cpr_hi"] + buf, row["s_near"], row["s_far"], row["s_next"]))
            elif not zone and red and cl < row["cpr_lo"] and cl > row["s_near"]:
                out.append(self._plan(row, "SHORT_CPR", SHORT, cl,
                                      row["cpr_hi"] + buf, row["s_near"], row["s_far"], row["s_next"]))

        if c.enable_cpr_hold_long and self._touched("cpr_from_above", blk):
            if green and cl > row["cpr_hi"] and cl < row["r_near"] and int(row["st_dir"]) == LONG:
                p = self._plan(row, "LONG_CPR_HOLD", LONG, cl,
                               row["cpr_lo"] - buf, row["r_near"], row["r_far"], row["r_next"])
                if p:
                    p.lots = c.half_lots
                out.append(p)

        if c.enable_break_retest:
            st = int(row["st_dir"])
            if f"support|{blk}" in self.broken and st == SHORT:
                if h >= row["s_far"] and cl < row["s_far"] and red:
                    out.append(self._plan(row, "BREAK_RETEST_SHORT", SHORT, cl,
                                          row["s_near"] + buf, row["s_next"],
                                          row["s_next"], row["s_next"] - 0.618 * row["range"]))
            if f"resistance|{blk}" in self.broken and st == LONG:
                if l <= row["r_far"] and cl > row["r_far"] and green:
                    out.append(self._plan(row, "BREAK_RETEST_LONG", LONG, cl,
                                          row["r_near"] - buf, row["r_next"],
                                          row["r_next"], row["r_next"] + 0.618 * row["range"]))
        return out

    def _plan(self, row, setup, side, entry, stop, t1, ext_trigger, t2) -> Optional[Plan]:
        if any(pd.isna(x) for x in (entry, stop, t1, ext_trigger, t2)):
            return None
        if side * (t1 - entry) <= 0:      # target must be ahead of entry
            return None
        st_agrees = int(row["st_dir"]) == side
        lots = self.cfg.lots if st_agrees else self.cfg.half_lots
        fvg_ok = any(d == side for _, d in self.recent_fvg)
        return Plan(setup=setup, side=side, entry=float(entry), stop=float(stop), t1=float(t1),
                    ext_trigger=float(ext_trigger), t2=float(t2), lots=lots,
                    ribbon_agrees=st_agrees, fvg_confirmed=fvg_ok,
                    boi_agrees=int(row["boi_dir"]) == side)

    def _passes_filters(self, p: Plan, blk) -> bool:
        c = self.cfg
        if c.one_signal_per_setup_per_block and (p.setup, blk) in self.used:
            return False
        if p.setup in SWEEP_SETUPS:       # tested as is: no RR / ribbon / FVG gates
            return 3 < p.risk <= c.sweep_max_risk
        if p.risk <= 3 or p.risk > c.max_risk_pts:
            return False
        if p.rr < c.min_rr:
            return False
        if not p.ribbon_agrees and not (c.allow_counter_ribbon and p.setup in ZONE_SETUPS):
            return False
        if c.require_fvg and not p.fvg_confirmed:
            return False
        if c.require_boi and not p.boi_agrees:
            return False
        return True

    # ── position lifecycle ──────────────────────────────────────────────

    def _open(self, ts: pd.Timestamp, row: pd.Series, plan: Plan) -> list[Event]:
        blk = row["block_start"]
        self.used.add((plan.setup, blk))
        self.trades_today += 1
        lots_target = self.cfg.lots if plan.setup != "LONG_CPR_HOLD" else self.cfg.half_lots
        pos = Position(id=next(self._ids), plan=plan, entry_time=ts, block_start=blk,
                       avg_price=plan.entry, lots_open=plan.lots, lots_target=lots_target,
                       stop=plan.stop, max_lots=plan.lots)
        self.position = pos
        return [Event("ENTRY", ts, pos.id, plan.side, plan.setup, plan.lots, plan.entry,
                      reason="ribbon" if plan.ribbon_agrees else "zone-early",
                      detail={"stop": plan.stop, "t1": plan.t1, "t2": plan.t2,
                              "rr": round(plan.rr, 2), "risk": round(plan.risk, 1),
                              "fvg": plan.fvg_confirmed, "boi": plan.boi_agrees})]

    def _check_range(self, ts, high, low, stop_only: bool = False) -> list[Event]:
        pos = self.position
        if pos is None:
            return []
        s = pos.side
        adverse = low if s == LONG else high
        favour = high if s == LONG else low
        same_bar_be = pos.stop_moved_bar is not None and pos.stop_moved_bar == ts
        if s * (adverse - pos.stop) <= 0 and not same_bar_be:
            reason = "BE" if pos.t1_done and math.isclose(pos.stop, pos.avg_price) else "SL"
            return self._exit_all(ts, pos.stop, reason)
        if stop_only:
            return []
        if pos.plan.exit_style == "level_pressure":
            if s * (favour - pos.plan.t1) >= 0:
                pos.reached = True
            return []
        events: list[Event] = []
        if not pos.t1_done and s * (favour - pos.plan.t1) >= 0:
            book = pos.lots_open // 2 if pos.lots_open >= 2 else pos.lots_open
            events += self._exit(ts, pos.plan.t1, book, "T1")
            if self.position is not None:
                pos.t1_done = True
                if self.cfg.be_after_t1:
                    pos.stop = pos.avg_price
                    pos.stop_moved_bar = ts   # this bar's earlier range can't hit the new stop
        if self.position is not None and pos.t1_done and pos.extended \
                and s * (favour - pos.plan.t2) >= 0:
            events += self._exit_all(ts, pos.plan.t2, "T2")
        return events

    def _manage_on_close(self, ts: pd.Timestamp, row: pd.Series) -> list[Event]:
        pos = self.position
        s = pos.side
        st = int(row["st_dir"])
        events: list[Event] = []

        if pos.plan.exit_style == "level_pressure":
            buy_p, sell_p = pressure(row)
            if pos.reached and ((s == LONG and sell_p) or (s == SHORT and buy_p)):
                events += self._exit_all(ts, row["close"], "LEVEL+P")
            return events

        if not pos.t1_done and not pos.added and pos.lots_open < pos.lots_target and st == s:
            add = pos.lots_target - pos.lots_open
            pos.avg_price = (pos.avg_price * pos.lots_open + row["close"] * add) / pos.lots_target
            pos.lots_open = pos.lots_target
            pos.max_lots = pos.lots_target
            pos.added = True
            events.append(Event("ADD", ts, pos.id, s, pos.plan.setup, add, row["close"],
                                reason="ribbon agrees"))

        if pos.t1_done:
            if not pos.extended and s * (row["close"] - pos.plan.ext_trigger) > 0 and st == s:
                pos.extended = True
            prev = self.prev
            reversal = prev is not None and (
                (s == LONG and row["close"] < row["open"] and row["close"] < prev["low"]) or
                (s == SHORT and row["close"] > row["open"] and row["close"] > prev["high"])
            )
            ribbon_flip = prev is not None and st != s and int(prev["st_dir"]) == s
            if ribbon_flip:
                events += self._exit_all(ts, row["close"], "RIBBON")
            elif reversal:
                events += self._exit_all(ts, row["close"], "REVERSAL")
        return events

    def _exit(self, ts, price, lots, reason) -> list[Event]:
        pos = self.position
        lots = min(lots, pos.lots_open)
        pts = pos.side * (price - pos.avg_price) * lots
        pos.realized_pts += pts
        pos.lots_open -= lots
        pos.exits.append((ts, price, lots, reason))
        final = pos.lots_open == 0
        ev = Event("EXIT", ts, pos.id, pos.side, pos.plan.setup, lots, float(price),
                   reason=reason, final=final, detail={"pts": round(pts, 2)})
        if final:
            self._close(pos, reason)
        return [ev]

    def _exit_all(self, ts, price, reason) -> list[Event]:
        pos = self.position
        if pos is None or pos.lots_open == 0:
            return []
        return self._exit(ts, price, pos.lots_open, reason)

    def _close(self, pos: Position, reason: str) -> None:
        per_full = pos.realized_pts / self.cfg.lots
        self.day_pts += per_full
        if reason == "SL" and pos.realized_pts < 0:
            self.cooldown_until = self.n + self.cfg.cooldown_bars_after_stop
        self.closed.append(pos)
        self.position = None
