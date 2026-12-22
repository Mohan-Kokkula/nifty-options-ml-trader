"""
run_scalp.py -- live GRP scalping loop (PAPER by default).

    python -m scalp.run_scalp                 # paper: signals + Telegram, no orders
    python -m scalp.run_scalp --live          # real orders, ONLY if DRY_RUN=false too

Every SCALP_POLL_SECS it pulls the last SCALP_DATA_BARS 1-minute bars of GIFT
Nifty (NSEIX:NIFTY1!) through core.tv_fetcher, rebuilds the GRP levels and
ribbon, feeds every newly CLOSED bar to the engine, and checks the forming
bar's high/low for intrabar stops and targets. Events go to the executor.

It runs alongside main.py or on its own. It does not touch main.py's state;
risk limits are shared through the same RiskManager state file when live.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    _env = ROOT / "config" / "settings.env"
    if _env.exists():
        load_dotenv(_env)
except ImportError:
    pass

from scalp.config import ScalpConfig                     # noqa: E402
from scalp.executor import ScalpExecutor                  # noqa: E402
from scalp.grp_indicator import build_frame               # noqa: E402
from scalp.rules import GRPScalpEngine                    # noqa: E402

logger = logging.getLogger("scalp")
_stop = False


def _on_signal(*_):
    global _stop
    _stop = True
    logger.warning("stop requested -- finishing the current loop")


def _now_ist() -> datetime:
    return datetime.utcnow() + timedelta(hours=5, minutes=30)


def build_live_stack(cfg: ScalpConfig, live: bool):
    """Kotak client + risk + audit + Telegram, wired the same way as main.py."""
    from config import load_config
    from notifications.telegram_notifier import TelegramNotifier
    from security import AuditLogger, RateLimiter, RiskManager

    app = load_config()
    notifier = TelegramNotifier(
        enabled=os.getenv("TELEGRAM_ENABLED", "false").lower() == "true",
        bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
    )
    client = None
    want_quotes = os.getenv("SCALP_PAPER_USE_KOTAK", "true").lower() == "true"
    if live or want_quotes:
        from core.kotak_neo_client import KotakNeoClient
        client = KotakNeoClient(
            consumer_key=app.kotak.consumer_key, environment=app.kotak.environment,
            neo_fin_key=app.kotak.neo_fin_key or None,
            rate_limiter=RateLimiter(app.security.rate_limit_per_sec),
            mobile=app.kotak.mobile, password=app.kotak.password,
            totp_secret=app.kotak.totp_secret, ucc=app.kotak.ucc, mpin=app.kotak.mpin,
        )
    risk = RiskManager(
        max_daily_loss=app.trading.max_daily_loss,
        max_loss_per_trade=app.trading.max_loss_per_trade,
        max_open_positions=app.trading.max_open_positions,
        state_file=os.getenv("SCALP_RISK_STATE", "data/scalp_risk_state.json"),
        drawdown_pause_pct=app.trading.drawdown_pause_pct,
        consecutive_loss_pause_threshold=app.trading.consecutive_loss_pause_threshold,
        pause_cooldown_min=app.trading.pause_cooldown_min,
    ) if live else None
    audit = AuditLogger(log_path=app.security.audit_log_path,
                        enabled=app.security.audit_log_enabled) if live else None
    return app, client, risk, audit, notifier


def fetch_bars(cfg: ScalpConfig) -> pd.DataFrame:
    from core.tv_fetcher import TVFetcher
    df = TVFetcher().get_ohlcv(cfg.data_symbol, cfg.data_exchange, 1, cfg.data_bars)
    if df.empty:
        return df
    df.index = pd.DatetimeIndex(df.index) + pd.Timedelta(minutes=cfg.data_tz_offset_min)
    return df[["open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])]


class ScalpLoop:
    def __init__(self, cfg: ScalpConfig, executor: ScalpExecutor):
        self.cfg = cfg
        self.exe = executor
        self.engine = GRPScalpEngine(cfg)
        self.last_closed: pd.Timestamp | None = None
        self._warmed = False

    def step(self, df: pd.DataFrame, now: datetime) -> None:
        if df.empty or len(df) < 120:
            logger.warning("not enough bars (%d)", len(df))
            return
        frame = build_frame(df, fvg_min=self.cfg.fvg_min_size, cpr_overrides=self.cfg.cpr_overrides,
                            lr_len=self.cfg.sweep_trend_len)
        bar_end = frame.index + pd.Timedelta(minutes=1)
        closed = frame[bar_end <= pd.Timestamp(now)]
        forming = frame[bar_end > pd.Timestamp(now)]

        if not self._warmed:
            # replay today's closed bars silently so zone touches / broken
            # levels / used setups are known, but never act on history
            today = closed[closed.index.normalize() == pd.Timestamp(now).normalize()]
            for ts, row in today.iloc[:-1].iterrows():
                self.engine.on_bar(ts, row)
            if self.engine.position is not None:
                logger.warning("history replay ended in a position -- ignoring it (no order was placed)")
                self.engine.abandon()
            # history was never traded: keep the block memory, clear the counters
            self.engine.trades_today = 0
            self.engine.day_pts = 0.0
            self.engine.cooldown_until = -1
            self.engine.closed.clear()
            self.last_closed = today.index[-2] if len(today) > 1 else None
            self._warmed = True

        self.exe.retry_pending_exits()
        new = closed if self.last_closed is None else closed[closed.index > self.last_closed]
        lag = (pd.Timestamp(now) - (closed.index[-1] + pd.Timedelta(minutes=1))).total_seconds() \
            if len(closed) else 1e9
        last_px = float(forming["close"].iloc[-1]) if len(forming) else None
        for ts, row in new.iterrows():
            stale = lag > self.cfg.max_data_lag_sec
            had_position = self.engine.position is not None
            events = self.engine.on_bar(ts, row)
            for ev in events:
                if ev.kind == "ENTRY" and (stale or not self.exe.can_enter):
                    logger.warning("entry %s suppressed (%s)", ev.setup,
                                   "stale data" if stale else self.exe.halted_reason or "pending exits")
                    self.engine.abandon()
                    continue
                if ev.kind == "ENTRY" and ts == new.index[-1] and self.engine.position is not None:
                    # the order goes out now, not at the zone: re-check the trade at the real price
                    px = last_px if last_px is not None else float(row["close"])
                    plan = self.engine.position.plan
                    planned_risk = plan.risk
                    rr = self.engine.reprice_entry(px)
                    live_risk = abs(px - self.engine.position.stop)
                    # sweep entries were tested without an RR gate: only require the
                    # target level to still be ahead of the fill
                    min_rr = 1e-9 if plan.exit_style == "level_pressure" else self.cfg.live_min_rr
                    if rr < min_rr or live_risk < 0.5 * planned_risk:
                        logger.info("entry %s skipped: price %.1f leaves RR %.2f, risk %.1f "
                                    "(planned %.1f)", ev.setup, px, rr, live_risk, planned_risk)
                        self.engine.abandon()
                        continue
                    ev.price = px
                    ev.detail["rr"] = round(rr, 2)
                elif ev.kind == "ENTRY" and ts != new.index[-1]:
                    logger.warning("entry %s at %s is from a catch-up bar -- not trading it",
                                   ev.setup, ts.strftime("%H:%M"))
                    self.engine.abandon()
                    continue
                ok = self.exe.handle(ev)
                if ev.kind == "ENTRY" and not ok:
                    self.engine.abandon()
            if had_position or events:
                logger.info("%s close=%.1f st=%+d events=%s", ts.strftime("%H:%M"), row["close"],
                            int(row["st_dir"]), [f"{e.kind}:{e.reason}" for e in events])
            self.last_closed = ts

        if len(forming) and self.engine.position is not None:
            f = forming.iloc[-1]
            for ev in self.engine.check_price(forming.index[-1], f["high"], f["low"]):
                self.exe.handle(ev)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GRP scalper live loop")
    ap.add_argument("--live", action="store_true",
                    help="send real orders (also requires DRY_RUN=false)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    args = ap.parse_args(argv)

    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("logs/scalp.log")])

    cfg = ScalpConfig.from_env()
    dry_run = os.getenv("DRY_RUN", "true").strip().lower() in ("true", "1", "yes")
    live = args.live and not dry_run
    if args.live and dry_run:
        logger.warning("--live given but DRY_RUN is true -> staying in PAPER mode")
    logger.warning("GRP scalper starting in %s mode | lots=%d x %d | stop buffer %.0f | min RR %.1f",
                   "🔴 LIVE" if live else "🟢 PAPER", cfg.lots, cfg.lot_size, cfg.stop_buffer, cfg.min_rr)

    _, client, risk, audit, notifier = build_live_stack(cfg, live)
    exe = ScalpExecutor(cfg, live=live, client=client, risk_manager=risk, audit=audit,
                        notifier=notifier)
    loop = ScalpLoop(cfg, exe)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    while not _stop:
        now = _now_ist()
        if now.weekday() < 5 and now.time() >= cfg.entry_start.replace(minute=max(0, cfg.entry_start.minute - 10)):
            try:
                loop.step(fetch_bars(cfg), now)
            except Exception:                                   # noqa: BLE001
                logger.exception("loop step failed")
        if args.once:
            break
        if now.time() > cfg.square_off and loop.engine.position is None and not exe.legs:
            logger.info("after square-off and flat -- exiting for the day")
            break
        time.sleep(cfg.poll_secs)
    if exe.legs:
        logger.critical("exiting with open legs %s -- check Kotak Neo", list(exe.legs.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
