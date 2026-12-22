"""
grp_indicator.py -- Golden Ratio Profile maths in pandas.

Formulas follow the user's Pine rebuild ("MK-Golden Ratio Profile -- Rebuild",
USER;e0b156fe05cb40cc820008173e62bcfa) with one correction found while
validating against the live chart: hourly blocks start at hh:15 and run over
ALL GIFT Nifty bars (pre-open included), so the 09:15 block's levels come from
the 08:15-09:15 GIFT hour, not from the previous day's last hour.

Everything here is a pure function of a 1-minute OHLCV DataFrame indexed by
IST-naive timestamps, so the same code drives the backtest and the live loop.

Golden levels for a block come from the PREVIOUS block, read as a Heikin-Ashi
candle (the first bar of the new block is included in the finished range, as
the original indicator does):

    haC = (open + high + low + close) / 4
    haO = (prev haO + prev haC) / 2          (first block: (open + close) / 2)
    haH = max(high, haO)   haL = min(low, haO)
    rg  = haH - haL        mid = (haH + haL) / 2

    Golden Resistance zone = [haH, mid + 0.618 rg]
    Golden Support zone    = [mid - 0.618 rg, haL]
    Golden CPR             = mid and (haL + 0.38 rg if bullish else haH - 0.38 rg)
    Next levels            = haH + 0.618 rg  /  haL - 0.618 rg

Known gap: the original indicator's CPR differs from this formula on some
falling hours (by 15-30 points). Use ``cpr_overrides`` to pin CPR to the
values shown on the chart until the formula is matched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

BLOCK_OFFSET = pd.Timedelta(minutes=15)
BLOCK_LEN = pd.Timedelta(minutes=60)

LEVEL_COLUMNS = [
    "block_start", "r_far", "r_near", "cpr_hi", "cpr_lo", "cpr_mid",
    "s_near", "s_far", "r_next", "s_next", "range",
]


@dataclass(frozen=True)
class BlockLevels:
    """Golden levels that apply to one hourly block."""

    block_start: pd.Timestamp
    r_far: float     # top of Golden Resistance zone
    r_near: float    # bottom of Golden Resistance zone (HA high)
    cpr_hi: float
    cpr_lo: float
    s_near: float    # top of Golden Support zone (HA low)
    s_far: float     # bottom of Golden Support zone
    r_next: float    # next level above resistance
    s_next: float    # next level below support
    range: float

    @property
    def cpr_mid(self) -> float:
        return (self.cpr_hi + self.cpr_lo) / 2


def _check_ohlc(df: pd.DataFrame) -> None:
    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"OHLC columns missing: {sorted(missing)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex (IST-naive)")
    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be sorted ascending")


def block_start(ts: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Start of the hh:15-aligned hourly block each timestamp belongs to."""
    idx = pd.DatetimeIndex(ts)
    return (idx - BLOCK_OFFSET).floor("60min") + BLOCK_OFFSET


def compute_block_levels(
    df: pd.DataFrame,
    golden: float = 0.618,
    cpr_edge: float = 0.38,
    seed_ha: Optional[tuple[float, float]] = None,
    cpr_overrides: Optional[Mapping[pd.Timestamp, tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Golden levels per block, indexed by the block they APPLY to.

    Args:
        df: 1-minute OHLC(V), IST-naive DatetimeIndex, sorted.
        seed_ha: optional (haO, haC) of the block before the first block in
            ``df`` -- lets a short window reproduce the chart exactly. Without a
            seed the HA chain starts at the first block and converges within a
            few hours (each block halves the seed error).
        cpr_overrides: {block_start: (cpr_lo, cpr_hi)} to pin CPR to chart values.
    """
    _check_ohlc(df)
    if df.empty:
        return pd.DataFrame(columns=LEVEL_COLUMNS).set_index("block_start")

    blocks = block_start(df.index)
    starts = pd.DatetimeIndex(pd.unique(blocks))
    grouped = df.groupby(blocks, sort=True)
    agg = grouped.agg(
        o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last")
    ).reindex(starts)
    first_hi = grouped["high"].first().reindex(starts)
    first_lo = grouped["low"].first().reindex(starts)

    ha_o_prev, ha_c_prev = (seed_ha if seed_ha else (None, None))
    rows = []
    for i in range(1, len(starts)):
        prev = agg.iloc[i - 1]
        f_h = max(prev.h, first_hi.iloc[i])
        f_l = min(prev.l, first_lo.iloc[i])
        ha_c = (prev.o + f_h + f_l + prev.c) / 4
        ha_o = (prev.o + prev.c) / 2 if ha_o_prev is None else (ha_o_prev + ha_c_prev) / 2
        ha_o_prev, ha_c_prev = ha_o, ha_c
        ha_h = max(f_h, ha_o)
        ha_l = min(f_l, ha_o)
        rg = ha_h - ha_l
        mid = (ha_h + ha_l) / 2
        c2 = ha_l + cpr_edge * rg if ha_c >= ha_o else ha_h - cpr_edge * rg
        cpr_lo, cpr_hi = min(mid, c2), max(mid, c2)
        start = starts[i]
        if cpr_overrides and start in cpr_overrides:
            lo, hi = cpr_overrides[start]
            cpr_lo, cpr_hi = min(lo, hi), max(lo, hi)
        rows.append({
            "block_start": start,
            "r_far": mid + golden * rg,
            "r_near": ha_h,
            "cpr_hi": cpr_hi,
            "cpr_lo": cpr_lo,
            "cpr_mid": (cpr_hi + cpr_lo) / 2,
            "s_near": ha_l,
            "s_far": mid - golden * rg,
            "r_next": ha_h + golden * rg,
            "s_next": ha_l - golden * rg,
            "range": rg,
        })
    out = pd.DataFrame(rows, columns=LEVEL_COLUMNS)
    return out.set_index("block_start")


def levels_for_block(levels: pd.DataFrame, start: pd.Timestamp) -> Optional[BlockLevels]:
    if start not in levels.index:
        return None
    r = levels.loc[start]
    return BlockLevels(
        block_start=start, r_far=r.r_far, r_near=r.r_near, cpr_hi=r.cpr_hi,
        cpr_lo=r.cpr_lo, s_near=r.s_near, s_far=r.s_far, r_next=r.r_next,
        s_next=r.s_next, range=r.range,
    )


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]   # ta.tr(true)
    return tr


def _band_direction(o4: np.ndarray, up: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """Sticky trend state: flips to -1 when ohlc4 < lower band, +1 when > upper band."""
    out = np.empty(len(o4), dtype=np.int8)
    d = 1
    for i in range(len(o4)):
        if not np.isnan(up[i]):
            if d == 1 and o4[i] < up[i]:
                d = -1
            elif d == -1 and o4[i] > dn[i]:
                d = 1
        out[i] = d
    return out


def add_trend_columns(
    df: pd.DataFrame,
    st_len: int = 13,
    st_atr_len: int = 11,
    st_mult: float = 0.8,
    boi_range_len: int = 5,
    boi_mult: float = 0.63,
) -> pd.DataFrame:
    """Scalper-Trend ribbon (st_dir, st_trail) and Break-Out-Identifier (boi_dir).

    Scalper-Trend: EMA13(ohlc4) +- 0.8 * ATR(11) (Wilder), sticky direction.
    BOI:           EMA13(ohlc4) +- 0.63 * SMA(TR, 5), sticky direction.
    """
    _check_ohlc(df)
    out = df.copy()
    o4 = (out["open"] + out["high"] + out["low"] + out["close"]) / 4
    e13 = o4.ewm(span=st_len, adjust=False).mean()
    tr = _true_range(out)
    atr = tr.ewm(alpha=1 / st_atr_len, adjust=False).mean()
    atr.iloc[: st_atr_len - 1] = np.nan
    st_up = (e13 - st_mult * atr).to_numpy()
    st_dn = (e13 + st_mult * atr).to_numpy()
    st_dir = _band_direction(o4.to_numpy(), st_up, st_dn)
    out["st_dir"] = st_dir
    out["st_trail"] = np.where(st_dir == 1, st_up, st_dn)

    atr_b = tr.rolling(boi_range_len).mean().to_numpy()
    b_up = e13.to_numpy() - boi_mult * atr_b
    b_dn = e13.to_numpy() + boi_mult * atr_b
    out["boi_dir"] = _band_direction(o4.to_numpy(), b_up, b_dn)
    return out


def add_fvg_columns(df: pd.DataFrame, min_size: float = 3.0) -> pd.DataFrame:
    """Three-candle fair value gaps.

    Bullish at bar i: low[i] > high[i-2]  -> gap [high[i-2], low[i]]
    Bearish at bar i: high[i] < low[i-2]  -> gap [high[i], low[i-2]]
    """
    _check_ohlc(df)
    out = df.copy()
    h2 = out["high"].shift(2)
    l2 = out["low"].shift(2)
    bull = (out["low"] > h2) & ((out["low"] - h2) >= min_size)
    bear = (out["high"] < l2) & ((l2 - out["high"]) >= min_size)
    out["fvg_bull"] = bull.fillna(False)
    out["fvg_bear"] = bear.fillna(False)
    out["fvg_lo"] = np.where(bull, h2, np.where(bear, out["high"], np.nan))
    out["fvg_hi"] = np.where(bull, out["low"], np.where(bear, l2, np.nan))
    return out


def add_regression_slope(df: pd.DataFrame, length: int = 60) -> pd.DataFrame:
    """``lr_slope``: slope (points per bar) of the least-squares line through the
    last ``length`` closes -- the "1-hour regression trend" from the GRP webinar.

    Same value as Pine's ``ta.linreg(close, length, 0) - ta.linreg(close, length, 1)``.
    """
    _check_ohlc(df)
    out = df.copy()
    y = out["close"].to_numpy(dtype=float)
    slope = np.full(len(y), np.nan)
    if len(y) >= length:
        xc = np.arange(length, dtype=float) - (length - 1) / 2.0
        win = np.lib.stride_tricks.sliding_window_view(y, length)
        slope[length - 1:] = win @ xc / float(xc @ xc)
    out["lr_slope"] = slope
    return out


def build_frame(
    df: pd.DataFrame,
    fvg_min: float = 3.0,
    seed_ha: Optional[tuple[float, float]] = None,
    cpr_overrides: Optional[Mapping[pd.Timestamp, tuple[float, float]]] = None,
    lr_len: int = 60,
) -> pd.DataFrame:
    """One frame with OHLC, ribbon, BOI, FVG flags, the 60-bar regression slope
    and the block's Golden levels."""
    frame = add_regression_slope(add_fvg_columns(add_trend_columns(df), fvg_min), lr_len)
    levels = compute_block_levels(df, seed_ha=seed_ha, cpr_overrides=cpr_overrides)
    frame["block_start"] = block_start(frame.index)
    frame = frame.join(levels, on="block_start")
    return frame
