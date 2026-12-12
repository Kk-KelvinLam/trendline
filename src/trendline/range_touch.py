"""Intraday fade: touch predicted High/Low; no take-profit; stop-loss kept.

High-win-rate setup. Fade side is the High/Low side with more room back to
prior close. For sector/stock, Close q50 must agree with that side
(+10bps long / -10bps short) or the card flattens — Close cannot flip the side.
Paper ledger uses RTH 5-minute bars (``fill_fade_bars``) and only opens if the
trigger prints before 10:00 America/New_York (first 30 minutes of RTH). Daily
OHLC ``fill_fade`` remains the walk-forward simulator.

Conservative fill: stop wins when it prints. If a later bar *opens through*
the stop, fill at that open (gap slippage — not the theoretical stop). No
take-profit: if still open, flatten at the last bar close (same-day book; no
overnight). If the session open is already through the trigger, a resting
limit fills at that open (not skipped). If that open is already through the
stop, exit immediately at the open.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np

import pandas as pd

from trendline.config import (
    ATR_SL_MULT,
    CLOSE_GATE_MIN_RET,
    FADE_MIN_ATR,
    PAPER_ENTRY_CUTOFF_ET,
    RANGE_ATR_MIN,
)


@dataclass(frozen=True)
class FadeSetup:
    side: int  # +1 long, -1 short, 0 none
    entry: float
    tp: float
    sl: float
    room: float
    reason: str


@dataclass(frozen=True)
class FillResult:
    ret: float
    exit_px: float
    reason: str
    entry_ts: str | None = None  # America/New_York ISO when known (5m)
    exit_ts: str | None = None
    # Actual fill price when it differs from the theoretical limit (gap-open).
    fill_px: float | None = None


def _fmt_ts(ts) -> str | None:
    if ts is None:
        return None
    try:
        t = pd.Timestamp(ts)
    except Exception:
        return str(ts)
    if pd.isna(t):
        return None
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York")
        return t.isoformat()
    return t.isoformat()


def _ny_time(ts) -> time | None:
    """Bar clock in America/New_York, or None if the index has no timestamp."""
    if ts is None:
        return None
    try:
        t = pd.Timestamp(ts)
    except Exception:
        return None
    if pd.isna(t):
        return None
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York")
    return t.time()


def _past_entry_cutoff(ts) -> bool:
    """True when this bar starts at or after PAPER_ENTRY_CUTOFF_ET (NY).

    Bars with no timestamp do not trip the cutoff (unit tests / daily OHLC).
    """
    clock = _ny_time(ts)
    if clock is None:
        return False
    hh, mm = PAPER_ENTRY_CUTOFF_ET
    return clock >= time(hh, mm)


def predicted_range(close: float, q90h: float, q10l: float) -> float:
    return (q90h - q10l) * close


def range_too_tight(close: float, atr: float, q90h: float, q10l: float) -> bool:
    rng = predicted_range(close, q90h, q10l)
    return (not np.isfinite(rng)) or (not np.isfinite(atr)) or (rng < RANGE_ATR_MIN * atr)


def _long_levels(close: float, atr: float, q50l: float, q10l: float) -> tuple[float, float, float, float]:
    entry = close * (1.0 + q50l)
    tp = close
    sl = min(close * (1.0 + q10l), entry - ATR_SL_MULT * atr)
    room = close - entry
    return entry, tp, sl, room


def _short_levels(close: float, atr: float, q50h: float, q90h: float) -> tuple[float, float, float, float]:
    entry = close * (1.0 + q50h)
    tp = close
    sl = max(close * (1.0 + q90h), entry + ATR_SL_MULT * atr)
    room = entry - close
    return entry, tp, sl, room


def choose_setup(
    close: float,
    atr: float,
    q50h: float,
    q50l: float,
    q10l: float,
    q90h: float,
    allowed: bool,
    q50c: float | None = None,
) -> FadeSetup:
    """Pick the High/Low side with more fade room; Close may only veto, not flip.

    When q50c is set (sector/stock): the preferred side needs Close q50 at least
    +CLOSE_GATE_MIN_RET to stay long or -CLOSE_GATE_MIN_RET to stay short.
    Disagreement flattens. Shared passes q50c=None and skips this check.
    """
    if not allowed:
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "range_model_does_not_beat_baseline")
    if not np.isfinite(close) or close <= 0 or not np.isfinite(atr) or atr <= 0:
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "bad_price")
    if range_too_tight(close, atr, q90h, q10l):
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "range_too_tight")

    le, ltp, lsl, lroom = _long_levels(close, atr, q50l, q10l)
    se, stp, ssl, sroom = _short_levels(close, atr, q50h, q90h)
    min_room = FADE_MIN_ATR * atr
    long_ok = np.isfinite(le) and lroom >= min_room and lsl < le < close
    short_ok = np.isfinite(se) and sroom >= min_room and close < se < ssl

    if long_ok and (not short_ok or lroom >= sroom):
        preferred = FadeSetup(1, float(le), float(ltp), float(lsl), float(lroom), "fade_to_prior_close")
    elif short_ok:
        preferred = FadeSetup(-1, float(se), float(stp), float(ssl), float(sroom), "fade_to_prior_close")
    else:
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "fade_room_too_small")

    close_gate = q50c is not None and np.isfinite(q50c)
    if not close_gate:
        return preferred
    if preferred.side == 1 and float(q50c) < float(CLOSE_GATE_MIN_RET):
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "close_disagrees_with_fade")
    if preferred.side == -1 and float(q50c) > -float(CLOSE_GATE_MIN_RET):
        return FadeSetup(0, float("nan"), float("nan"), float("nan"), 0.0, "close_disagrees_with_fade")
    return preferred


def gapped_through(side: int, next_open: float, entry: float) -> bool:
    if not np.isfinite(next_open) or next_open <= 0:
        return True
    if side == 1:
        return next_open <= entry
    if side == -1:
        return next_open >= entry
    return True


def _side_ret(side: int, exit_px: float, fill_px: float) -> float:
    return (exit_px / fill_px - 1.0) if side == 1 else (fill_px - exit_px) / fill_px


def fill_fade(
    side: int,
    entry: float,
    tp: float,
    sl: float,
    next_open: float,
    next_high: float,
    next_low: float,
    next_close: float,
) -> FillResult | None:
    """Daily OHLC fade fill. No TP; SL kept; gap-open fills at the open.

    ``tp`` is accepted for call-site compat but ignored (no take-profit).
    """
    _ = tp
    if side == 0:
        return None
    if not np.isfinite(next_open) or next_open <= 0:
        return None

    def _done(exit_px: float, reason: str, fill_px: float) -> FillResult:
        gap = fill_px if fill_px != entry else None
        return FillResult(_side_ret(side, exit_px, fill_px), exit_px, reason, fill_px=gap)

    if gapped_through(side, next_open, entry):
        fill_px = float(next_open)
        # Open already through stop → exit at open.
        if side == 1 and next_open <= sl:
            return _done(next_open, "sl", fill_px)
        if side == -1 and next_open >= sl:
            return _done(next_open, "sl", fill_px)
        hit_sl = (next_low <= sl) if side == 1 else (next_high >= sl)
        if hit_sl:
            return _done(sl, "sl", fill_px)
        return _done(next_close, "close", fill_px)

    if side == 1:
        if next_low > entry:
            return None
        if next_open <= sl:
            return _done(next_open, "sl", entry)
        hit_sl = next_low <= sl
        if hit_sl:
            return _done(sl, "sl", entry)
        return _done(next_close, "close", entry)

    if next_high < entry:
        return None
    if next_open >= sl:
        return _done(next_open, "sl", entry)
    hit_sl = next_high >= sl
    if hit_sl:
        return _done(sl, "sl", entry)
    return _done(next_close, "close", entry)


def _ohlc(bar) -> tuple[float, float, float, float]:
    if isinstance(bar, dict):
        return float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
    return float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])


def _as_bar_seq(bars) -> list[tuple]:
    """Normalize to list of (timestamp|None, OHLC row). Avoid list(df)=columns."""
    if bars is None:
        return []
    if hasattr(bars, "iterrows"):
        return [(idx, row) for idx, row in bars.iterrows()]
    if hasattr(bars, "iloc") and not isinstance(bars, (list, tuple, dict)):
        out = []
        for i in range(len(bars)):
            row = bars.iloc[i]
            idx = bars.index[i] if hasattr(bars, "index") else None
            out.append((idx, row))
        return out
    seq = []
    for item in list(bars):
        if isinstance(item, (tuple, list)) and len(item) == 2 and not isinstance(item[0], (int, float)):
            seq.append((item[0], item[1]))
        else:
            seq.append((None, item))
    return seq


def fill_fade_bars(
    side: int,
    entry: float,
    tp: float,
    sl: float,
    bars,
) -> FillResult | None:
    """Walk RTH (or any ordered) OHLC bars for a same-session fade fill.

    Gap-through entry uses the *first* bar open: resting limit fills at that
    open (not skipped). Until filled the normal way, long triggers on
    low<=entry / short on high>=entry at price=entry. After fill (including
    the fill bar): SL only — no take-profit. Both SL and a theoretical TP in
    the same bar → SL. Still open on the last bar → flatten at that close
    (reason=close). Prints of levels *before* the entry fill are ignored.
    If the bar index has America/New_York timestamps, a first touch at or
    after PAPER_ENTRY_CUTOFF_ET (10:00 ET) is ignored (no new entry).
    Management after a morning fill still runs until the last bar.
    Gap-open fills at 09:30 are before this cutoff.

    ``tp`` is accepted for call-site compat but ignored (no take-profit).

    Returns ``FillResult`` with America/New_York ``entry_ts`` / ``exit_ts`` when
    the bar index carries timestamps (Yahoo 5m). ``fill_px`` is set when the
    actual entry differs from the theoretical limit (gap-open fill).
    """
    _ = tp
    if side == 0:
        return None
    seq = _as_bar_seq(bars)
    if not seq:
        return None

    first_ts, first_bar = seq[0]
    first_open, _, _, _ = _ohlc(first_bar)
    if not np.isfinite(first_open) or first_open <= 0:
        return None

    def _done(exit_px: float, reason: str, entry_ts, exit_ts, fill_px: float) -> FillResult:
        gap = float(fill_px) if float(fill_px) != float(entry) else None
        return FillResult(
            _side_ret(side, exit_px, fill_px),
            exit_px,
            reason,
            _fmt_ts(entry_ts),
            _fmt_ts(exit_ts),
            fill_px=gap,
        )

    def _manage(fill_px: float, ts, bar, entry_ts) -> FillResult | None:
        o, h, l, _c = _ohlc(bar)
        if side == 1 and o <= sl:
            return _done(o, "sl", entry_ts, ts, fill_px)
        if side == -1 and o >= sl:
            return _done(o, "sl", entry_ts, ts, fill_px)
        hit_sl = (l <= sl) if side == 1 else (h >= sl)
        if hit_sl:
            return _done(sl, "sl", entry_ts, ts, fill_px)
        return None

    if gapped_through(side, first_open, entry):
        if _past_entry_cutoff(first_ts):
            return None
        fill_px = float(first_open)
        res = _manage(fill_px, first_ts, first_bar, first_ts)
        if res is not None:
            return res
        for ts, bar in seq[1:]:
            res = _manage(fill_px, ts, bar, first_ts)
            if res is not None:
                return res
        last_ts, last_bar = seq[-1]
        last_close = _ohlc(last_bar)[3]
        return _done(last_close, "close", first_ts, last_ts, fill_px)

    filled = False
    entry_ts = None
    for ts, bar in seq:
        o, h, l, _c = _ohlc(bar)
        if not filled:
            if _past_entry_cutoff(ts):
                continue
            if side == 1:
                if l > entry:
                    continue
            else:
                if h < entry:
                    continue
            filled = True
            entry_ts = ts
            res = _manage(entry, ts, bar, entry_ts)
            if res is not None:
                return res
            continue

        res = _manage(entry, ts, bar, entry_ts)
        if res is not None:
            return res

    if not filled:
        return None
    last_ts, last_bar = seq[-1]
    last_close = _ohlc(last_bar)[3]
    return _done(last_close, "close", entry_ts, last_ts, entry)
