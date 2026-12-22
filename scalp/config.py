"""
ScalpConfig -- every tunable of the GRP scalper, read from SCALP_* env vars.

Defaults encode the rules agreed on 2026-12-16/17:
  * stop = 20 points beyond the FAR edge of the zone (support lower line,
    CPR top, resistance top)
  * T1 = first touch of the next Golden level, book half there
  * take a trade only if T1 is at least 1.5 x the risk
  * counter-ribbon entries at half size, add the rest when the ribbon agrees
  * FVGs confirm, they are not a signal on their own
All prices are GIFT Nifty (NSEIX:NIFTY1!) points -- the chart the levels are
read from. Orders go to NIFTY weekly options on NSE.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

import pandas as pd


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _time(name: str, default: str) -> time:
    hh, mm = _env(name, default).split(":")
    return time(int(hh), int(mm))


@dataclass
class ScalpConfig:
    # ── data ────────────────────────────────────────────────────────────
    data_symbol: str = "NIFTY1!"
    data_exchange: str = "NSEIX"
    data_bars: int = 1500                 # ~25 GIFT hours -> HA chain fully converged
    data_tz_offset_min: int = 0           # add to fetched timestamps to get IST
    max_data_lag_sec: int = 180           # newest closed bar older than this -> no entries

    # ── session ─────────────────────────────────────────────────────────
    entry_start: time = time(9, 20)
    entry_end: time = time(15, 0)
    square_off: time = time(15, 15)

    # ── rules ───────────────────────────────────────────────────────────
    stop_buffer: float = 20.0             # points beyond the zone's far edge
    min_rr: float = 1.5                   # T1 distance / risk
    live_min_rr: float = 1.2              # re-checked at the real fill price (live/paper loop)
    max_risk_pts: float = 45.0            # skip trades needing a wider stop
    touch_lookback: int = 3               # bars a zone touch stays "live"
    entry_mode: str = "zone_touch"        # "zone_touch" (fill at the zone) | "bounce_close"
    enable_support_long: bool = True
    enable_resistance_short: bool = True
    enable_cpr_short: bool = True
    enable_cpr_hold_long: bool = True     # CPR acting as support (half size)
    enable_break_retest: bool = True
    # GRP sweep-and-reclaim (backtested Sep-Dec 2026 on 1-min GIFT, see README)
    enable_sweep: bool = False
    sweep_min_wick: float = 2.0           # wick must go this far beyond the level
    sweep_stop_pad: float = 3.0           # stop = sweep wick -/+ this
    sweep_max_risk: float = 40.0
    sweep_trend_filter: bool = True       # longs only if the regression slope is up, shorts if down
    sweep_trend_len: int = 60             # bars in the regression ("1-hour trend")
    allow_counter_ribbon: bool = True     # zone entries before the ribbon turns
    require_fvg: bool = False
    require_boi: bool = False
    fvg_min_size: float = 3.0
    fvg_lookback: int = 5
    be_after_t1: bool = True              # move stop to entry once T1 is booked
    cooldown_bars_after_stop: int = 3
    one_signal_per_setup_per_block: bool = False   # off: a setup may fire again after a stop/exit
    max_trades_per_day: int = 6
    max_daily_loss_pts: float = 120.0     # backtest + paper guard (live also uses RiskManager)

    # ── sizing / instrument ─────────────────────────────────────────────
    lots: int = 2                         # full size; half size = lots // 2 (min 1)
    lot_size: int = 65
    itm_offset: int = 100                 # CE strike = ATM - offset, PE strike = ATM + offset
                                          # (the GRP webinar uses 200: premium ~200-300)
    strike_step: int = 50
    option_delta: float = 0.65            # for rupee estimates only
    cost_per_order: float = 40.0          # brokerage + charges estimate per order (Rs)
    product: str = "MIS"
    use_exchange_sl: bool = False         # see executor.py before enabling

    # ── live loop ───────────────────────────────────────────────────────
    poll_secs: int = 10
    journal_path: str = "logs/scalp_journal.csv"
    state_path: str = "data/scalp_state.json"
    cpr_overrides_path: str = "config/scalp_cpr_overrides.json"

    cpr_overrides: dict = field(default_factory=dict)

    @property
    def half_lots(self) -> int:
        return max(1, self.lots // 2)

    @classmethod
    def from_env(cls) -> "ScalpConfig":
        c = cls(
            data_symbol=_env("SCALP_DATA_SYMBOL", cls.data_symbol),
            data_exchange=_env("SCALP_DATA_EXCHANGE", cls.data_exchange),
            data_bars=int(_env("SCALP_DATA_BARS", str(cls.data_bars))),
            data_tz_offset_min=int(_env("SCALP_DATA_TZ_OFFSET_MIN", str(cls.data_tz_offset_min))),
            max_data_lag_sec=int(_env("SCALP_MAX_DATA_LAG_SEC", str(cls.max_data_lag_sec))),
            entry_start=_time("SCALP_ENTRY_START", "09:20"),
            entry_end=_time("SCALP_ENTRY_END", "15:00"),
            square_off=_time("SCALP_SQUARE_OFF", "15:15"),
            stop_buffer=float(_env("SCALP_STOP_BUFFER", str(cls.stop_buffer))),
            min_rr=float(_env("SCALP_MIN_RR", str(cls.min_rr))),
            live_min_rr=float(_env("SCALP_LIVE_MIN_RR", str(cls.live_min_rr))),
            max_risk_pts=float(_env("SCALP_MAX_RISK_PTS", str(cls.max_risk_pts))),
            touch_lookback=int(_env("SCALP_TOUCH_LOOKBACK", str(cls.touch_lookback))),
            entry_mode=_env("SCALP_ENTRY_MODE", cls.entry_mode),
            enable_support_long=_bool("SCALP_ENABLE_SUPPORT_LONG", cls.enable_support_long),
            enable_resistance_short=_bool("SCALP_ENABLE_RESISTANCE_SHORT", cls.enable_resistance_short),
            enable_cpr_short=_bool("SCALP_ENABLE_CPR_SHORT", cls.enable_cpr_short),
            enable_cpr_hold_long=_bool("SCALP_ENABLE_CPR_HOLD_LONG", cls.enable_cpr_hold_long),
            enable_break_retest=_bool("SCALP_ENABLE_BREAK_RETEST", cls.enable_break_retest),
            enable_sweep=_bool("SCALP_ENABLE_SWEEP", cls.enable_sweep),
            sweep_min_wick=float(_env("SCALP_SWEEP_MIN_WICK", str(cls.sweep_min_wick))),
            sweep_stop_pad=float(_env("SCALP_SWEEP_STOP_PAD", str(cls.sweep_stop_pad))),
            sweep_max_risk=float(_env("SCALP_SWEEP_MAX_RISK", str(cls.sweep_max_risk))),
            sweep_trend_filter=_bool("SCALP_SWEEP_TREND_FILTER", cls.sweep_trend_filter),
            sweep_trend_len=int(_env("SCALP_SWEEP_TREND_LEN", str(cls.sweep_trend_len))),
            allow_counter_ribbon=_bool("SCALP_ALLOW_COUNTER_RIBBON", cls.allow_counter_ribbon),
            require_fvg=_bool("SCALP_REQUIRE_FVG", cls.require_fvg),
            require_boi=_bool("SCALP_REQUIRE_BOI", cls.require_boi),
            fvg_min_size=float(_env("SCALP_FVG_MIN_SIZE", str(cls.fvg_min_size))),
            fvg_lookback=int(_env("SCALP_FVG_LOOKBACK", str(cls.fvg_lookback))),
            be_after_t1=_bool("SCALP_BE_AFTER_T1", cls.be_after_t1),
            cooldown_bars_after_stop=int(_env("SCALP_COOLDOWN_BARS", str(cls.cooldown_bars_after_stop))),
            one_signal_per_setup_per_block=_bool("SCALP_ONE_SIGNAL_PER_SETUP_PER_BLOCK",
                                                 cls.one_signal_per_setup_per_block),
            max_trades_per_day=int(_env("SCALP_MAX_TRADES_PER_DAY", str(cls.max_trades_per_day))),
            max_daily_loss_pts=float(_env("SCALP_MAX_DAILY_LOSS_PTS", str(cls.max_daily_loss_pts))),
            lots=int(_env("SCALP_LOTS", str(cls.lots))),
            lot_size=int(_env("SCALP_LOT_SIZE", _env("DEFAULT_QTY", str(cls.lot_size)))),
            itm_offset=int(_env("SCALP_ITM_OFFSET", str(cls.itm_offset))),
            option_delta=float(_env("SCALP_OPTION_DELTA", str(cls.option_delta))),
            cost_per_order=float(_env("SCALP_COST_PER_ORDER", str(cls.cost_per_order))),
            product=_env("SCALP_PRODUCT", cls.product),
            use_exchange_sl=_bool("SCALP_USE_EXCHANGE_SL", cls.use_exchange_sl),
            poll_secs=int(_env("SCALP_POLL_SECS", str(cls.poll_secs))),
            journal_path=_env("SCALP_JOURNAL_PATH", cls.journal_path),
            state_path=_env("SCALP_STATE_PATH", cls.state_path),
            cpr_overrides_path=_env("SCALP_CPR_OVERRIDES", cls.cpr_overrides_path),
        )
        c.cpr_overrides = load_cpr_overrides(c.cpr_overrides_path)
        c.validate()
        return c

    def validate(self) -> None:
        if self.entry_mode not in ("bounce_close", "zone_touch"):
            raise ValueError(f"SCALP_ENTRY_MODE must be bounce_close or zone_touch, got {self.entry_mode!r}")
        if self.lots < 1 or self.lot_size < 1:
            raise ValueError("SCALP_LOTS and SCALP_LOT_SIZE must be >= 1")
        if self.stop_buffer <= 0 or self.min_rr <= 0:
            raise ValueError("SCALP_STOP_BUFFER and SCALP_MIN_RR must be > 0")
        if self.sweep_trend_len < 2:
            raise ValueError("SCALP_SWEEP_TREND_LEN must be >= 2")
        if self.itm_offset < 0 or self.itm_offset % self.strike_step:
            raise ValueError(f"SCALP_ITM_OFFSET must be a multiple of {self.strike_step}")


def load_cpr_overrides(path: str) -> dict:
    """{"2026-12-17 10:15": [cpr_lo, cpr_hi], ...} -> {Timestamp: (lo, hi)}.

    Use this to pin CPR to the values the original indicator shows on the
    chart for a block, while the rebuild's CPR formula is still being matched.
    """
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    return {pd.Timestamp(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
