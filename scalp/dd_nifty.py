"""
dd_nifty.py -- DD Nifty rules on 5-minute NSE:NIFTY bars (indicators + engine).

Entry, all four on the same CLOSED candle:

                          CALL (LONG)              PUT (SHORT)
    SuperTrend (10, 3)    up (price above it)      down (price below it)
    RSI (14)              > 70                     < 30
    Daily pivots          close > R1               close < S1
    Bollinger (20, 2)     close > upper band       close < lower band

The call side is the published rule set; the put side is a mirror image of it.

Exit, whichever comes first:
    SL   price touches the stop. It is set once at entry and never trailed:
           "candle"  entry candle's low (call) / high (put)
           "line"    call: lowest of R1, the entry candle's low and the previous
                     candle's low; put: highest of S1 and the two highs
           "none"    no stop
    ST   SuperTrend flips against the trade (candle close)
    EOD  15:15

No entry on the candle that closed a trade; after that a new signal may enter
again. The engine only returns Events, it never talks to a broker.

    python -m scalp.dd_nifty --csv data/nifty_5m.csv      # replay a CSV (IST)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd

from scalp.rules import LONG, SHORT, Event

BAR = pd.Timedelta(minutes=5)
STOPS = ("candle", "line", "none")
SESSION_START, SESSION_END = time(9, 15), time(15, 30)


@dataclass(frozen=True)
class DDRules:
    st_len: int = 10
    st_mult: float = 3.0
    rsi_len: int = 14
    rsi_long: float = 70.0
    rsi_short: float = 30.0
    bb_len: int = 20
    bb_mult: float = 2.0
    last_entry: time = time(15, 0)       # the entry candle must close by then
    square_off: time = time(15, 15)


# ── indicators (same maths as Pine's ta.*) ──────────────────────────────

def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder average seeded with the SMA of the first n valid values (ta.rma)."""
    out = np.full(len(x), np.nan)
    ok = np.flatnonzero(~np.isnan(x))
    if len(ok) < n:
        return out
    i0 = ok[0] + n - 1
    out[i0] = x[ok[0]:i0 + 1].mean()
    for i in range(i0 + 1, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return out


def rsi(close: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(close, prepend=np.nan)
    up = rma(np.where(np.isnan(d), np.nan, np.maximum(d, 0)), n)
    dn = rma(np.where(np.isnan(d), np.nan, np.maximum(-d, 0)), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dn == 0, 100.0, np.where(up == 0, 0.0, 100 - 100 / (1 + up / dn)))


def supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int, mult: float):
    """(line, trend) with trend +1 = up, -1 = down."""
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr = rma(tr, n)
    mid = (h + l) / 2
    up, lo = mid + mult * atr, mid - mult * atr
    line, trend = np.full(len(c), np.nan), np.full(len(c), -1)
    for i in range(1, len(c)):
        if np.isnan(atr[i]):
            continue
        if np.isnan(atr[i - 1]):
            line[i] = up[i]
            continue
        if not (lo[i] > lo[i - 1] or c[i - 1] < lo[i - 1]):
            lo[i] = lo[i - 1]
        if not (up[i] < up[i - 1] or c[i - 1] > up[i - 1]):
            up[i] = up[i - 1]
        if trend[i - 1] == -1:
            trend[i] = 1 if c[i] > up[i] else -1
        else:
            trend[i] = -1 if c[i] < lo[i] else 1
        line[i] = lo[i] if trend[i] == 1 else up[i]
    return line, trend


def build_dd_frame(df: pd.DataFrame, r: DDRules = DDRules()) -> pd.DataFrame:
    """OHLC (IST-naive 5-minute index) -> frame with indicators and ``signal``."""
    t = df.index.time
    f = df.loc[(t >= SESSION_START) & (t < SESSION_END), ["open", "high", "low", "close"]].copy()
    h, l, c = (f[k].to_numpy(float) for k in ("high", "low", "close"))
    f["st_line"], f["trend"] = supertrend(h, l, c, r.st_len, r.st_mult)
    f["rsi"] = rsi(c, r.rsi_len)
    m = f["close"].rolling(r.bb_len).mean()
    sd = f["close"].rolling(r.bb_len).std(ddof=0)
    f["bb_up"], f["bb_lo"] = m + r.bb_mult * sd, m - r.bb_mult * sd

    day = f.index.normalize()
    d = f.groupby(day).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"),
                           t0=("open", lambda s: s.index[0].time())).shift(1)
    # the first day in a fetched window may be cut off: no pivots from it
    d.loc[d["t0"] != SESSION_START, ["h", "l", "c"]] = np.nan
    pp = (d["h"] + d["l"] + d["c"]) / 3
    f["r1"] = (2 * pp - d["l"]).reindex(day).to_numpy()
    f["s1"] = (2 * pp - d["h"]).reindex(day).to_numpy()

    call = (f.trend == 1) & (f.rsi > r.rsi_long) & (f.close > f.r1) & (f.close > f.bb_up)
    put = (f.trend == -1) & (f.rsi < r.rsi_short) & (f.close < f.s1) & (f.close < f.bb_lo)
    f["signal"] = np.where(call, LONG, np.where(put, SHORT, 0))
    f["line_long"] = np.minimum(f.r1, np.minimum(f.low, f.low.shift(1)))
    f["line_short"] = np.maximum(f.s1, np.maximum(f.high, f.high.shift(1)))
    return f


# ── engine ──────────────────────────────────────────────────────────────

@dataclass
class DDPosition:
    id: int                  # YYMMDDHHMM of the entry candle: the same after a restart
    side: int
    entry_time: pd.Timestamp
    entry: float             # signal candle close
    stop: float              # nan when the book runs without a stop


class DDEngine:
    """Feed closed 5-minute rows with ``on_bar``; feed the forming candle with
    ``check_price`` so the stop fires inside the candle."""

    def __init__(self, rules: DDRules = DDRules(), stop: str = "candle", lots: int = 1,
                 setup: str = "DD_STOP"):
        if stop not in STOPS:
            raise ValueError(f"stop must be one of {STOPS}, got {stop!r}")
        self.rules, self.stop_mode, self.lots, self.setup = rules, stop, lots, setup
        self.position: Optional[DDPosition] = None
        self.trades: list[dict] = []
        self._exit_bar: Optional[pd.Timestamp] = None

    def on_bar(self, ts: pd.Timestamp, row: pd.Series) -> list[Event]:
        r = self.rules
        end = (ts + BAR).time()
        if self.position is not None:
            ev = self._stop(ts, row["open"], row["high"], row["low"])
            if ev:
                return ev
            if row["trend"] == -self.position.side:
                return self._exit(ts, row["close"], "ST")
            if end >= r.square_off:
                return self._exit(ts, row["close"], "EOD")
            return []
        side = int(row["signal"])
        if side == 0 or end > r.last_entry or self._exit_bar == ts:
            return []
        stop = self._stop_price(row, side)
        p = self.position = DDPosition(int(ts.strftime("%y%m%d%H%M")), side, ts,
                                       float(row["close"]), stop)
        return [Event("ENTRY", ts, p.id, side, self.setup, self.lots, p.entry, reason="4/4",
                      detail={"stop": stop, "rsi": round(float(row["rsi"]), 1),
                              "supertrend": round(float(row["st_line"]), 1)})]

    def check_price(self, ts: pd.Timestamp, open_: float, high: float, low: float) -> list[Event]:
        return [] if self.position is None else self._stop(ts, open_, high, low)

    def _stop_price(self, row: pd.Series, side: int) -> float:
        if self.stop_mode == "none":
            return float("nan")
        if self.stop_mode == "line":
            return float(row["line_long"] if side == LONG else row["line_short"])
        return float(row["low"] if side == LONG else row["high"])

    def abandon(self) -> None:
        self.position = None

    def _stop(self, ts, open_, high, low) -> list[Event]:
        p = self.position
        if self.stop_mode == "none" or ts <= p.entry_time:
            return []
        if p.side == LONG and low <= p.stop:
            return self._exit(ts, min(open_, p.stop), "SL")
        if p.side == SHORT and high >= p.stop:
            return self._exit(ts, max(open_, p.stop), "SL")
        return []

    def _exit(self, ts, price, reason) -> list[Event]:
        p, price = self.position, float(price)
        self.position, self._exit_bar = None, ts
        pts = round(p.side * (price - p.entry), 2)
        self.trades.append({"entry_time": p.entry_time, "side": "CALL" if p.side == LONG else "PUT",
                            "entry": p.entry, "stop": p.stop, "exit_time": ts, "exit": price,
                            "reason": reason, "pts": pts})
        return [Event("EXIT", ts, p.id, p.side, self.setup, self.lots, price, reason=reason,
                      final=True, detail={"pts": pts})]


def replay(df: pd.DataFrame, stop: str = "candle", rules: DDRules = DDRules()) -> pd.DataFrame:
    engine = DDEngine(rules, stop)
    for ts, row in build_dd_frame(df, rules).iterrows():
        engine.on_bar(ts, row)
    return pd.DataFrame(engine.trades)


def main(argv=None) -> int:
    from scalp.backtest import load_csv
    ap = argparse.ArgumentParser(description="Replay the DD Nifty rules on a 5-minute CSV")
    ap.add_argument("--csv", required=True, help="NSE:NIFTY 5-minute CSV (IST)")
    ap.add_argument("--from", dest="start")
    args = ap.parse_args(argv)
    df = load_csv(args.csv)
    for stop in STOPS:
        t = replay(df, stop)
        if args.start and not t.empty:
            t = t[t.entry_time >= pd.Timestamp(args.start)]
        print(f"\n== stop = {stop}: {len(t)} trades")
        if len(t):
            print(t.to_string(index=False))
            print(f"total {t.pts.sum():+.1f} pts | avg {t.pts.mean():+.1f} | wins {(t.pts > 0).mean():.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
