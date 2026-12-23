"""
executor.py -- turn GRP engine Events into NIFTY option orders.

    LONG  signal -> BUY weekly CE, strike = ATM - SCALP_ITM_OFFSET (ITM)
    SHORT signal -> BUY weekly PE, strike = ATM + SCALP_ITM_OFFSET (ITM)
    ADD          -> BUY more of the same option
    EXIT         -> SELL that many lots of the option (MARKET, DAY)

Only option BUYING is done: a short index view is a long PE, so the account
never writes options.

Paper mode (default) logs what would be traded, with real option quotes when a
Kotak client is available. Live mode needs DRY_RUN=false AND --live on the
command line (see run_scalp.py) and goes through KotakNeoClient.place_order,
which already applies WithdrawalGuard + RateLimiter.

Safety rules carried over from core/kotak_neo_client.py:
  * BrokerCallTimeout on an order = outcome UNKNOWN. Never resubmit blindly:
    halt new entries, alert, and reconcile against the position book.
  * Exit orders that fail are queued and retried every loop; after
    MAX_EXIT_RETRIES the executor alerts loudly and stops opening trades.
    Kotak's MIS auto square-off remains the last backstop.

Exchange stop-loss (SCALP_USE_EXCHANGE_SL) is OFF by default. When on, a SL-L
SELL order rests at the exchange and is cancelled before every software exit
and re-placed for the remaining lots after a partial exit. Leave it off until
paper runs have confirmed the cancel/replace sequence on your account: a stale
SL that fires after a software exit would leave a short option position.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from scalp.config import ScalpConfig
from scalp.rules import LONG, Event

logger = logging.getLogger(__name__)

MAX_EXIT_RETRIES = 3

JOURNAL_FIELDS = [
    "logged_at", "mode", "kind", "bar_time", "position_id", "setup", "side", "lots", "qty",
    "index_price", "reason", "symbol", "strike", "option_type", "premium", "order_id",
    "status", "detail",
]


@dataclass
class OptionLeg:
    position_id: int
    symbol: str
    strike: int
    option_type: str
    expiry: str
    lots: int = 0
    avg_premium: float = 0.0
    index_entry: float = 0.0
    exchange_sl_id: str = ""
    realized_rupees: float = 0.0


@dataclass
class _PendingExit:
    event: Event
    attempts: int = 0


class ScalpExecutor:
    def __init__(self, cfg: ScalpConfig, live: bool, client=None, risk_manager=None,
                 audit=None, notifier=None, label: str = "GRP"):
        if live and client is None:
            raise ValueError("live mode needs a KotakNeoClient")
        self.cfg = cfg
        self.live = live
        self.client = client
        self.risk = risk_manager
        self.audit = audit
        self.notifier = notifier
        self.label = label
        self.legs: dict[int, OptionLeg] = {}
        self.pending_exits: list[_PendingExit] = []
        self.halted_reason: str = ""
        self._journal = Path(cfg.journal_path)
        self._journal.parent.mkdir(parents=True, exist_ok=True)

    # ── public ──────────────────────────────────────────────────────────

    @property
    def mode(self) -> str:
        return "LIVE" if self.live else "PAPER"

    @property
    def can_enter(self) -> bool:
        return not self.halted_reason and not self.pending_exits

    def handle(self, ev: Event) -> bool:
        """Execute one engine Event. Returns False when an ENTRY did not fill
        (the caller must then drop the engine's position)."""
        try:
            if ev.kind == "ENTRY":
                return self._entry(ev)
            if ev.kind == "ADD":
                return self._add(ev)
            if ev.kind == "EXIT":
                return self._exit(ev)
        except Exception as e:                      # noqa: BLE001 -- never crash the loop
            self._on_order_exception(ev, e)
            return ev.kind != "ENTRY"
        return True

    def retry_pending_exits(self) -> None:
        still = []
        for p in self.pending_exits:
            p.attempts += 1
            ok = False
            try:
                ok = self._exit(p.event, retry=True)
            except Exception as e:                  # noqa: BLE001
                logger.error("exit retry %d failed: %s", p.attempts, e)
            if not ok:
                if p.attempts >= MAX_EXIT_RETRIES:
                    self._halt(f"exit for position {p.event.position_id} failed "
                               f"{p.attempts}x -- CLOSE IT MANUALLY in Kotak Neo")
                still.append(p)
        self.pending_exits = still

    # ── order paths ─────────────────────────────────────────────────────

    def _entry(self, ev: Event) -> bool:
        if not self.can_enter:
            self._log(ev, status="SKIPPED", detail=self.halted_reason or "pending exits")
            return False
        if self.risk is not None:
            ok, why = self.risk.can_open_trade()
            if not ok:
                self._log(ev, status="RISK_BLOCK", detail=why)
                return False

        leg = self._resolve_option(ev)
        if leg is None:
            self._log(ev, status="NO_SYMBOL")
            return False
        qty = ev.lots * self.cfg.lot_size
        premium = self._premium(leg)

        order_id = ""
        if self.live:
            resp = self.client.place_order(symbol=leg.symbol, exchange="NFO", action="BUY",
                                           quantity=qty, price_type="MARKET",
                                           product=self.cfg.product, strategy="GRPScalp")
            if str(resp.get("status", "")).lower() != "success":
                self._log(ev, leg=leg, premium=premium, status="REJECTED", detail=str(resp))
                self._notify(f"{self.label} entry REJECTED {leg.symbol}: {resp}")
                return False
            order_id = str(resp.get("orderid", ""))
            if self.risk is not None:
                self.risk.record_trade_open()

        leg.lots = ev.lots
        leg.avg_premium = premium
        leg.index_entry = ev.price
        self.legs[ev.position_id] = leg
        if self.live and self.cfg.use_exchange_sl:
            self._place_exchange_sl(leg, ev)
        self._log(ev, leg=leg, premium=premium, order_id=order_id, status="FILLED")
        self._notify(self._entry_text(ev, leg, premium))
        return True

    def _add(self, ev: Event) -> bool:
        leg = self.legs.get(ev.position_id)
        if leg is None or not self.can_enter:
            self._log(ev, status="SKIPPED", detail="no leg / halted")
            return True                                 # keep engine running; size stays smaller
        qty = ev.lots * self.cfg.lot_size
        premium = self._premium(leg)
        order_id = ""
        if self.live:
            self._cancel_exchange_sl(leg)
            resp = self.client.place_order(symbol=leg.symbol, exchange="NFO", action="BUY",
                                           quantity=qty, price_type="MARKET",
                                           product=self.cfg.product, strategy="GRPScalp")
            if str(resp.get("status", "")).lower() != "success":
                self._log(ev, leg=leg, premium=premium, status="REJECTED", detail=str(resp))
                if self.cfg.use_exchange_sl:
                    self._place_exchange_sl(leg, ev)
                return True
            order_id = str(resp.get("orderid", ""))
        leg.avg_premium = (leg.avg_premium * leg.lots + premium * ev.lots) / (leg.lots + ev.lots)
        leg.index_entry = (leg.index_entry * leg.lots + ev.price * ev.lots) / (leg.lots + ev.lots)
        leg.lots += ev.lots
        if self.live and self.cfg.use_exchange_sl:
            self._place_exchange_sl(leg, ev)
        self._log(ev, leg=leg, premium=premium, order_id=order_id, status="FILLED")
        self._notify(f"{self.label} ADD {ev.lots} lot(s) {leg.symbol} @ ~{premium:.1f} (ribbon agrees)")
        return True

    def _exit(self, ev: Event, retry: bool = False) -> bool:
        leg = self.legs.get(ev.position_id)
        if leg is None:
            self._log(ev, status="NO_LEG")
            return True
        lots = min(ev.lots, leg.lots)
        qty = lots * self.cfg.lot_size
        premium = self._premium(leg)
        order_id = ""
        if self.live:
            self._cancel_exchange_sl(leg)
            resp = self.client.place_order(symbol=leg.symbol, exchange="NFO", action="SELL",
                                           quantity=qty, price_type="MARKET",
                                           product=self.cfg.product, strategy="GRPScalp")
            if str(resp.get("status", "")).lower() != "success":
                self._log(ev, leg=leg, premium=premium, status="EXIT_FAILED", detail=str(resp))
                if not retry:
                    self.pending_exits.append(_PendingExit(ev))
                    self._notify(f"{self.label} EXIT FAILED {leg.symbol} x{qty}: {resp} -- retrying")
                return False
            order_id = str(resp.get("orderid", ""))

        if premium > 0 and leg.avg_premium > 0:
            pnl = (premium - leg.avg_premium) * qty
            basis = ""
        else:   # no option quote (paper without Kotak): estimate from the index move
            basis = " (estimate, no option quote)"
            pnl = ev.side * (ev.price - leg.index_entry) * self.cfg.option_delta * qty
        leg.realized_rupees += pnl
        leg.lots -= lots
        if leg.lots > 0 and self.live and self.cfg.use_exchange_sl:
            self._place_exchange_sl(leg, ev)
        self._log(ev, leg=leg, premium=premium, order_id=order_id, status="FILLED",
                  detail=f"pnl~{pnl:.0f}{basis}")
        if leg.lots == 0:
            if self.live and self.risk is not None:
                self.risk.record_trade_close(leg.realized_rupees)
            self._notify(f"{self.label} EXIT {leg.symbol} ({ev.reason}) "
                         f"P&L ~Rs {leg.realized_rupees:.0f} [{self.mode}]")
            del self.legs[ev.position_id]
        else:
            self._notify(f"{self.label} booked {lots} lot(s) {leg.symbol} at {ev.reason} "
                         f"(~Rs {pnl:.0f}); {leg.lots} lot(s) running")
        return True

    # ── helpers ─────────────────────────────────────────────────────────

    def _resolve_option(self, ev: Event) -> Optional[OptionLeg]:
        opt = "CE" if ev.side == LONG else "PE"
        expiry = self._expiry()
        if self.client is None:                       # paper without a broker session
            return OptionLeg(ev.position_id, f"NIFTY{expiry}{opt}(paper)", 0, opt, expiry)
        spot = float(self.client._get_spot_price())
        step = self.cfg.strike_step
        atm = int(round(spot / step) * step)
        strike = atm - self.cfg.itm_offset if opt == "CE" else atm + self.cfg.itm_offset
        q = self.client.get_option_quote("NIFTY", expiry, strike, opt)
        symbol = q.get("symbol") or ""
        if not symbol:
            logger.error("could not resolve NIFTY %s %s %s", expiry, strike, opt)
            return None
        return OptionLeg(ev.position_id, symbol, strike, opt, expiry)

    def _expiry(self) -> str:
        from core.expiry_utils import get_expiry_date
        d = get_expiry_date()
        if d is None:
            raise RuntimeError("NIFTY_EXPIRY not set in config/settings.env")
        return d.strftime("%d%b%y").upper()

    def _premium(self, leg: OptionLeg) -> float:
        if self.client is None or leg.strike == 0:
            return 0.0
        try:
            q = self.client.get_option_quote("NIFTY", leg.expiry, leg.strike, leg.option_type)
            return float(q.get("ltp") or 0.0)
        except Exception as e:                        # noqa: BLE001
            logger.warning("premium quote failed: %s", e)
            return 0.0

    def _place_exchange_sl(self, leg: OptionLeg, ev: Event) -> None:
        stop_pts = abs(ev.detail.get("risk", 0)) or self.cfg.max_risk_pts
        trigger = max(0.05, leg.avg_premium - stop_pts * self.cfg.option_delta - 10)
        try:
            leg.exchange_sl_id = self.client.place_exchange_sl(
                symbol=leg.symbol, qty=leg.lots * self.cfg.lot_size,
                trigger_price=round(trigger, 1), limit_price=round(max(0.05, trigger - 5), 1),
                product=self.cfg.product) or ""
        except Exception as e:                        # noqa: BLE001
            self._notify(f"{self.label} exchange SL placement failed for {leg.symbol}: {e}")

    def _cancel_exchange_sl(self, leg: OptionLeg) -> None:
        if not (self.cfg.use_exchange_sl and leg.exchange_sl_id):
            return
        if not self.client.cancel_exchange_sl(leg.exchange_sl_id):
            raise RuntimeError(f"could not cancel exchange SL {leg.exchange_sl_id}; "
                               "not sending the exit to avoid a double sell")
        leg.exchange_sl_id = ""

    def _on_order_exception(self, ev: Event, e: Exception) -> None:
        from core.kotak_neo_client import BrokerCallTimeout
        if isinstance(e, BrokerCallTimeout):
            self._halt(f"broker TIMEOUT on {ev.kind} for position {ev.position_id}: "
                       "order state unknown, check Kotak Neo positions and orders")
        else:
            logger.exception("order for %s failed", ev.kind)
            if ev.kind == "EXIT":
                self.pending_exits.append(_PendingExit(ev))
        self._log(ev, status="EXCEPTION", detail=repr(e))

    def _halt(self, reason: str) -> None:
        if not self.halted_reason:
            self.halted_reason = reason
            logger.critical("GRP scalper HALTED: %s", reason)
            self._notify(f"🚨 {self.label} scalper halted: {reason}")
            if self.client is not None:
                try:
                    logger.critical("open positions: %s", self.client.get_open_nifty_positions())
                except Exception:                     # noqa: BLE001
                    pass

    def _entry_text(self, ev: Event, leg: OptionLeg, premium: float) -> str:
        d = ev.detail
        side = "LONG" if ev.side == LONG else "SHORT"
        if "t1" not in d:                             # no fixed target (DD Nifty)
            stop = d.get("stop", float("nan"))
            return (f"{self.label} {side} [{self.mode}] {ev.lots} lot(s) {leg.symbol} ~{premium:.1f}\n"
                    f"Nifty {ev.price:.1f} | SL {'none' if stop != stop else f'{stop:.1f}'} | "
                    f"exit on SuperTrend flip or 15:15 | RSI {d.get('rsi')}")
        return (f"{self.label} {side} {ev.setup} [{self.mode}] {ev.lots} lot(s) {leg.symbol} ~{premium:.1f}\n"
                f"GIFT {ev.price:.1f} | SL {d.get('stop', 0):.1f} | T1 {d.get('t1', 0):.1f} | "
                f"RR {d.get('rr')} | ribbon {ev.reason} | FVG {d.get('fvg')}")

    def _notify(self, text: str) -> None:
        logger.info(text)
        if self.notifier is not None:
            try:
                # HTML parse mode is the notifier default; it retries as plain text on a 400
                self.notifier.send_message(text.replace("<", "&lt;").replace(">", "&gt;"))
            except Exception as e:                    # noqa: BLE001
                logger.warning("notify failed: %s", e)

    def _log(self, ev: Event, leg: Optional[OptionLeg] = None, premium: float = 0.0,
             order_id: str = "", status: str = "", detail: str = "") -> None:
        new = not self._journal.exists()
        with self._journal.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=JOURNAL_FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "logged_at": datetime.now().isoformat(timespec="seconds"),
                "mode": self.mode, "kind": ev.kind, "bar_time": str(ev.time),
                "position_id": ev.position_id, "setup": ev.setup,
                "side": "LONG" if ev.side == LONG else "SHORT", "lots": ev.lots,
                "qty": ev.lots * self.cfg.lot_size, "index_price": round(ev.price, 2),
                "reason": ev.reason, "symbol": leg.symbol if leg else "",
                "strike": leg.strike if leg else "", "option_type": leg.option_type if leg else "",
                "premium": round(premium, 2), "order_id": order_id, "status": status,
                "detail": detail or (ev.detail if ev.detail else ""),
            })
        if self.audit is not None and status == "FILLED":
            self.audit.log(action=f"GRP_{ev.kind}", symbol=leg.symbol if leg else "",
                           side="BUY" if ev.kind in ("ENTRY", "ADD") else "SELL",
                           qty=ev.lots * self.cfg.lot_size, price=premium,
                           order_id=order_id, status=status, details=ev.reason)
