"""
backtest.py -- replay the GRP scalp rules on 1-minute GIFT Nifty bars.

Input: a CSV with columns datetime,open,high,low,close[,volume] in IST
(TradingView export of NSEIX:NIFTY1! 1m works as is), or --fetch to pull the
bars through the repo's TradingView fetcher (needs TV_USERNAME/TV_PASSWORD).
Include the GIFT pre-open bars: the 09:15 block's levels come from 08:15-09:15.

    python -m scalp.backtest --csv data/gift_nifty_1m.csv --from 2026-12-01
    python -m scalp.backtest --fetch --bars 5000 --out reports/scalp

Fills: entries at the signal bar's close (or at the zone in zone_touch mode),
stops and targets at their level when the bar's range reaches them, stop
checked first when a bar touches both. Points are GIFT index points; the
rupee column is an ESTIMATE (points x option delta x lot size - costs).
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pandas as pd

from scalp.config import ScalpConfig
from scalp.grp_indicator import build_frame
from scalp.rules import GRPScalpEngine, Position

logger = logging.getLogger(__name__)


def load_csv(path: str, tz_offset_min: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in ("datetime", "time", "date", "timestamp") if c in df.columns), None)
    if tcol is None:
        raise ValueError("CSV needs a datetime/time column")
    ts = df[tcol]
    if pd.api.types.is_numeric_dtype(ts):                 # unix seconds (UTC)
        idx = pd.to_datetime(ts, unit="s") + pd.Timedelta(hours=5, minutes=30)
    else:
        idx = pd.to_datetime(ts)
        if getattr(idx.dt, "tz", None) is not None:
            idx = idx.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    idx = idx + pd.Timedelta(minutes=tz_offset_min)
    out = df[["open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])]
    out = out.astype(float)
    out.index = pd.DatetimeIndex(idx, name="datetime")
    return out.sort_index()[~out.index.duplicated(keep="last")]


def fetch_tv(cfg: ScalpConfig, n_bars: int) -> pd.DataFrame:
    from core.tv_fetcher import TVFetcher
    df = TVFetcher().get_ohlcv(cfg.data_symbol, cfg.data_exchange, 1, n_bars)
    if df.empty:
        raise RuntimeError("TradingView returned no bars")
    df.index = pd.DatetimeIndex(df.index) + pd.Timedelta(minutes=cfg.data_tz_offset_min)
    return df


def run(df: pd.DataFrame, cfg: ScalpConfig, start: Optional[str] = None,
        end: Optional[str] = None) -> tuple[pd.DataFrame, GRPScalpEngine]:
    frame = build_frame(df, fvg_min=cfg.fvg_min_size, cpr_overrides=cfg.cpr_overrides,
                        lr_len=cfg.sweep_trend_len)
    engine = GRPScalpEngine(cfg)
    lo = pd.Timestamp(start) if start else None
    hi = pd.Timestamp(end) + pd.Timedelta(days=1) if end else None
    for ts, row in frame.iterrows():
        if lo is not None and ts < lo:
            continue
        if hi is not None and ts >= hi:
            break
        engine.on_bar(ts, row)
    return trades_frame(engine.closed, cfg), engine


def trades_frame(positions: list[Position], cfg: ScalpConfig) -> pd.DataFrame:
    rows = []
    for p in positions:
        last = p.exits[-1]
        orders = 1 + int(p.added) + len(p.exits)
        pts_full = p.realized_pts / cfg.lots
        rows.append({
            "date": p.entry_time.date(),
            "entry_time": p.entry_time.strftime("%H:%M"),
            "setup": p.plan.setup,
            "side": "LONG" if p.side > 0 else "SHORT",
            "entry": round(p.plan.entry, 2),
            "stop": round(p.plan.stop, 2),
            "t1": round(p.plan.t1, 2),
            "rr": round(p.plan.rr, 2),
            "ribbon": "with" if p.plan.ribbon_agrees else "early",
            "fvg": p.plan.fvg_confirmed,
            "lots": p.max_lots,
            "exits": "; ".join(f"{t.strftime('%H:%M')} {r} {lots}@{px:.1f}"
                               for t, px, lots, r in p.exits),
            "exit_time": last[0].strftime("%H:%M"),
            "exit_reason": last[3],
            "pts": round(p.realized_pts, 2),
            "pts_per_full_size": round(pts_full, 2),
            "est_rupees": round(p.realized_pts * cfg.option_delta * cfg.lot_size
                                - orders * cfg.cost_per_order, 0),
        })
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    wins = trades["pts"] > 0
    gross_win = trades.loc[wins, "pts"].sum()
    gross_loss = -trades.loc[~wins, "pts"].sum()
    daily = trades.groupby("date")["pts_per_full_size"].sum()
    return {
        "trades": len(trades),
        "win_rate": round(wins.mean(), 3),
        "pts_per_full_size": round(trades["pts_per_full_size"].sum(), 1),
        "avg_pts_per_trade": round(trades["pts_per_full_size"].mean(), 2),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else float("inf"),
        "est_rupees": round(trades["est_rupees"].sum(), 0),
        "days": len(daily),
        "green_days": int((daily > 0).sum()),
        "worst_day_pts": round(daily.min(), 1),
        "best_day_pts": round(daily.max(), 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest the GRP scalp rules")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="1-minute GIFT Nifty CSV (IST)")
    src.add_argument("--fetch", action="store_true", help="fetch via TradingView (TVFetcher)")
    ap.add_argument("--bars", type=int, default=5000)
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--entry-mode", choices=["bounce_close", "zone_touch"])
    ap.add_argument("--out", default="reports/scalp", help="folder for trades.csv / daily.csv")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = ScalpConfig.from_env()
    if args.entry_mode:
        cfg = replace(cfg, entry_mode=args.entry_mode)
    df = load_csv(args.csv, cfg.data_tz_offset_min) if args.csv else fetch_tv(cfg, args.bars)

    trades, _ = run(df, cfg, args.start, args.end)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trades.to_csv(out / "trades.csv", index=False)
    if not trades.empty:
        daily = trades.groupby("date").agg(
            trades=("pts", "size"), pts_per_full_size=("pts_per_full_size", "sum"),
            est_rupees=("est_rupees", "sum"))
        daily.to_csv(out / "daily.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(trades.drop(columns=["exits"]).to_string(index=False))
            print()
            print(daily.to_string())
    print()
    for k, v in summarize(trades).items():
        print(f"{k:>20}: {v}")
    print(f"\nWritten to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
