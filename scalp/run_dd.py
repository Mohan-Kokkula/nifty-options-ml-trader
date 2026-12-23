"""
run_dd.py -- DD Nifty PAPER loop on 5-minute NSE:NIFTY. It cannot send orders.

    python -m scalp.run_dd            # trade the day on paper
    python -m scalp.run_dd --once     # one cycle, to check data and login

Three paper books take the same entries, each with its own journal:
    DD_STOP     stop at the entry candle's low/high, else SuperTrend flip / 15:15
    DD_LINE     stop beyond the R1/S1 line and the previous candle, else the same
    DD_NOSTOP   SuperTrend flip / 15:15 only
Real Kotak option premiums are logged at every entry and exit when a Kotak
session is available (SCALP_PAPER_USE_KOTAK=true).

There is deliberately no --live switch: every executor is built with live=False.
Open paper trades are saved to DD_STATE_PATH, so a restart on the same day
picks them up again.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time as _time
from dataclasses import asdict, replace
from datetime import datetime, time
from pathlib import Path
from typing import Optional

import pandas as pd

from scalp.config import ScalpConfig
from scalp.dd_nifty import BAR, DDEngine, build_dd_frame
from scalp.executor import OptionLeg, ScalpExecutor
from scalp.rules import LONG, Event
from scalp.run_scalp import _now_ist, build_live_stack

logger = logging.getLogger("scalp.dd")

MIN_BARS = 300                      # SuperTrend and RSI need history to settle
START, FORCE_EXIT = time(9, 15), time(15, 20)


class Book:
    def __init__(self, name: str, stop: str, cfg: ScalpConfig, client=None, notifier=None):
        self.name = name
        self.engine = DDEngine(stop=stop, lots=cfg.lots, setup=name)
        folder = Path(cfg.journal_path)
        self.exe = ScalpExecutor(replace(cfg, journal_path=str(folder / f"{name.lower()}_journal.csv")),
                                 live=False, client=client, notifier=notifier, label=name)


class DDLoop:
    def __init__(self, cfg: ScalpConfig, client=None, notifier=None,
                 state_path: str = "data/dd_state.json", max_lag_sec: int = 90):
        self.books = [Book(name, stop, cfg, client, notifier) for name, stop in
                      (("DD_STOP", "candle"), ("DD_LINE", "line"), ("DD_NOSTOP", "none"))]
        self.state = Path(state_path)
        self.max_lag = max_lag_sec
        self.last_closed: Optional[pd.Timestamp] = None
        self._warm = False

    @property
    def flat(self) -> bool:
        return all(b.engine.position is None and not b.exe.legs for b in self.books)

    # ── one cycle ───────────────────────────────────────────────────────

    def step(self, df: pd.DataFrame, now: datetime) -> None:
        now = pd.Timestamp(now)
        if len(df) < MIN_BARS:
            logger.warning("only %d bars, need %d -- skipping", len(df), MIN_BARS)
            return
        frame = build_dd_frame(df)
        closed = frame[frame.index + BAR <= now]
        forming = frame[frame.index + BAR > now]
        today = closed[closed.index.normalize() == now.normalize()]
        last_px = float((forming if len(forming) else closed)["close"].iloc[-1])
        if not self._warm:
            self._warm_up(today, now, last_px)

        new = today if self.last_closed is None else today[today.index > self.last_closed]
        for ts, row in new.iterrows():
            fresh = ts == today.index[-1] and (now - (ts + BAR)).total_seconds() <= self.max_lag
            for b in self.books:
                b.exe.retry_pending_exits()
                for ev in b.engine.on_bar(ts, row):
                    self._apply(b, ev, fresh, last_px)
            self.last_closed = ts

        if len(forming):
            f = forming.iloc[-1]
            for b in self.books:
                for ev in b.engine.check_price(forming.index[-1], f["open"], f["high"], f["low"]):
                    self._apply(b, ev, True, last_px)

        if now.time() >= FORCE_EXIT:        # the 15:10 candle never arrived
            self.force_flat(now, last_px)

    def force_flat(self, now: pd.Timestamp, price: float) -> None:
        for b in self.books:
            if b.engine.position is not None:
                for ev in b.engine._exit(now.floor("5min"), price, "EOD-FORCED"):
                    self._apply(b, ev, True, price)

    def _apply(self, b: Book, ev: Event, fresh: bool, last_px: float) -> None:
        if ev.kind == "ENTRY":
            p = b.engine.position
            passed = b.engine.stop_mode != "none" and p.side * (last_px - p.stop) <= 0
            if not fresh or passed:
                logger.warning("%s entry at %s skipped: %s", b.name, ev.time.strftime("%H:%M"),
                               "price is already beyond the stop" if passed else "data is late")
                b.engine.abandon()
                return
            ev.detail["signal_close"] = ev.price
            ev.price = p.entry = last_px     # the price available after the candle closed
            if not b.exe.handle(ev):
                b.engine.abandon()
        else:
            b.exe.handle(ev)
        self._save()

    # ── restart ─────────────────────────────────────────────────────────

    def _warm_up(self, today: pd.DataFrame, now: pd.Timestamp, last_px: float) -> None:
        """Replay today's candles silently, then re-attach the saved paper trades."""
        saved = {}
        if self.state.exists():
            raw = json.loads(self.state.read_text())
            if raw.get("day") == str(now.date()):
                saved = raw["books"]
        for b in self.books:
            for ts, row in today.iloc[:-1].iterrows():
                b.engine.on_bar(ts, row)
            legs = {leg["position_id"]: leg for leg in saved.get(b.name, [])}
            p = b.engine.position
            if p is not None and p.id not in legs:
                logger.info("%s: the %s signal was not traded (not running then)", b.name,
                            p.entry_time.strftime("%H:%M"))
                b.engine.abandon()
            for pid, leg in legs.items():
                b.exe.legs[pid] = OptionLeg(**leg)
                if p is not None and p.id == pid:
                    p.entry = leg["index_entry"]
                    logger.info("%s: resumed %s", b.name, leg["symbol"])
                    continue
                # its exit came while the loop was off: close it at today's price now
                side = LONG if leg["option_type"] == "CE" else -LONG
                b.exe.handle(Event("EXIT", now, pid, side, b.name, leg["lots"], last_px,
                                   reason="CLOSED-LATE", final=True))
            b.engine.trades.clear()
        self.last_closed = today.index[-2] if len(today) > 1 else None
        self._warm = True
        self._save(now)

    def _save(self, now: Optional[pd.Timestamp] = None) -> None:
        self._day = str(now.date()) if now is not None else self._day
        self.state.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps({"day": self._day, "books": {
            b.name: [asdict(leg) for leg in b.exe.legs.values()] for b in self.books}}, indent=1))
        tmp.replace(self.state)

    def summary(self) -> str:
        out = ["DD Nifty paper day:"]
        for b in self.books:
            pts = [t["pts"] for t in b.engine.trades]
            out.append(f"{b.name}: {len(pts)} trade(s), {sum(pts):+.1f} index pts")
        return "\n".join(out)


def expiry_problem(today) -> str:
    """Why NIFTY_EXPIRY can't be used ('' = fine). Without it no option can be priced."""
    from core.expiry_utils import get_expiry_date
    d = get_expiry_date()
    if d is None:
        return "NIFTY_EXPIRY is missing or unreadable"
    return f"NIFTY_EXPIRY {d:%d%b%y} is in the past" if d < today else ""


def fetch_bars(cfg: ScalpConfig) -> pd.DataFrame:
    from core.tv_fetcher import TVFetcher
    df = TVFetcher().get_ohlcv("NIFTY", "NSE", 5, 1500)
    if not df.empty:
        df.index = pd.DatetimeIndex(df.index) + pd.Timedelta(minutes=cfg.data_tz_offset_min)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DD Nifty paper loop (no live mode)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    args = ap.parse_args(argv)
    for d in ("logs", "data"):
        Path(d).mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("logs/dd_nifty.log")])

    cfg = replace(ScalpConfig.from_env(), lots=int(os.getenv("DD_LOTS", "1")),
                  itm_offset=int(os.getenv("DD_ITM_OFFSET", "200")),
                  journal_path=os.getenv("DD_JOURNAL_DIR", "logs"))
    cfg.validate()
    _, client, _, _, notifier = build_live_stack(cfg, live=False)
    loop = DDLoop(cfg, client, notifier, os.getenv("DD_STATE_PATH", "data/dd_state.json"),
                  int(os.getenv("DD_MAX_LAG_SEC", "90")))
    logger.warning("DD Nifty starting | PAPER only | %d lot(s) x %d | ITM %d", cfg.lots,
                   cfg.lot_size, cfg.itm_offset)
    problem = expiry_problem(_now_ist().date())
    if problem:
        loop.books[0].exe._notify(f"DD Nifty not started: {problem}. Update config/settings.env.")
        return 1
    try:
        while True:
            now = _now_ist()
            if args.once or (now.weekday() < 5 and now.time() >= START):
                try:
                    loop.step(fetch_bars(cfg), now)
                except Exception:                           # noqa: BLE001
                    logger.exception("loop step failed")
            if args.once:
                return 0
            if now.weekday() >= 5 or now.time() >= FORCE_EXIT and (loop.flat or now.time() >= time(15, 40)):
                break
            _time.sleep(cfg.poll_secs)
    except KeyboardInterrupt:
        logger.warning("stopped by hand -- open paper trades stay in %s", loop.state)
        return 0
    if not loop.flat:
        logger.error("still open on paper at the end of the day: check %s", loop.state)
    loop.books[0].exe._notify(loop.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
