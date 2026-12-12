"""Synthetic RTH 5m fill sequences — no network."""

import pandas as pd

from trendline.range_touch import fill_fade_bars


def _bars(*rows):
    return [{"open": o, "high": h, "low": l, "close": c} for o, h, l, c in rows]


def test_levels_before_entry_then_flatten_is_close():
    bars = _bars(
        (99.0, 101.0, 98.5, 100.5),
        (99.0, 99.5, 97.5, 99.0),
        (99.0, 99.2, 98.8, 99.1),
    )
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, bars)
    assert filled is not None
    assert filled.reason == "close"
    assert filled.exit_px == 99.1
    assert abs(filled.ret - (99.1 / 98.0 - 1.0)) < 1e-12


def test_same_bar_sl_wins_even_if_prior_close_prints():
    bars = _bars((99.0, 101.0, 95.5, 100.0))
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, bars)
    assert filled is not None
    assert filled.reason == "sl"
    assert filled.exit_px == 96.0
    assert filled.ret < 0


def test_gap_through_fills_at_open():
    """Open already through entry → resting limit fills at the open (not miss)."""
    long_f = fill_fade_bars(1, 98.0, 100.0, 96.0, _bars((97.0, 99.0, 96.5, 98.0)))
    assert long_f is not None
    assert long_f.fill_px == 97.0
    assert long_f.reason == "close"
    assert long_f.exit_px == 98.0
    assert abs(long_f.ret - (98.0 / 97.0 - 1.0)) < 1e-12

    # Open through entry but not through SL; high stays below SL.
    short_f = fill_fade_bars(-1, 102.0, 100.0, 104.0, _bars((103.0, 103.5, 101.0, 102.5)))
    assert short_f is not None
    assert short_f.fill_px == 103.0
    assert short_f.reason == "close"
    assert short_f.exit_px == 102.5


def test_gap_through_open_also_through_stop_exits_at_open():
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, _bars((95.0, 96.0, 94.0, 95.5)))
    assert filled is not None
    assert filled.reason == "sl"
    assert filled.exit_px == 95.0
    assert filled.fill_px == 95.0


def test_last_bar_flatten_close():
    bars = _bars(
        (99.0, 99.5, 97.5, 98.5),
        (98.5, 99.0, 98.0, 98.8),
        (98.8, 99.0, 98.5, 98.7),
    )
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, bars)
    assert filled is not None
    assert filled.reason == "close"
    assert filled.exit_px == 98.7


def test_short_fill_no_tp_flattens_at_close():
    """Prior-close level may print; without take-profit we hold to session close."""
    bars = _bars(
        (101.0, 102.5, 100.5, 101.5),
        (101.0, 101.5, 99.5, 100.0),
    )
    filled = fill_fade_bars(-1, 102.0, 100.0, 104.0, bars)
    assert filled is not None
    assert filled.reason == "close"
    assert filled.exit_px == 100.0
    assert abs(filled.ret - (102.0 - 100.0) / 102.0) < 1e-12


def test_never_touched_is_miss():
    bars = _bars(
        (99.0, 99.5, 98.5, 99.0),
        (99.0, 99.2, 98.6, 98.9),
    )
    assert fill_fade_bars(1, 98.0, 100.0, 96.0, bars) is None


def test_touch_at_or_after_1000_et_is_miss():
    idx = pd.DatetimeIndex(
        [
            "2026-09-14 10:00:00",
            "2026-09-14 10:05:00",
            "2026-09-14 15:55:00",
        ],
        tz="America/New_York",
    )
    df = pd.DataFrame(
        {
            "open": [99.0, 99.0, 99.0],
            "high": [99.5, 99.5, 99.2],
            "low": [97.5, 97.5, 98.8],
            "close": [99.0, 99.0, 99.1],
        },
        index=idx,
    )
    assert fill_fade_bars(1, 98.0, 100.0, 96.0, df) is None


def test_touch_before_1000_et_still_fills():
    idx = pd.DatetimeIndex(
        [
            "2026-09-14 09:55:00",
            "2026-09-14 10:00:00",
            "2026-09-14 15:55:00",
        ],
        tz="America/New_York",
    )
    df = pd.DataFrame(
        {
            "open": [99.0, 99.0, 99.0],
            "high": [99.5, 99.5, 99.2],
            "low": [97.5, 98.8, 98.8],
            "close": [98.5, 99.0, 99.1],
        },
        index=idx,
    )
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, df)
    assert filled is not None
    assert filled.reason == "close"
    assert filled.entry_ts is not None and "09:55" in filled.entry_ts


def test_entry_exit_timestamps_from_index():
    idx = pd.DatetimeIndex(
        [
            "2026-09-14 09:30:00",
            "2026-09-14 09:35:00",
            "2026-09-14 09:40:00",
        ],
        tz="America/New_York",
    )
    df = pd.DataFrame(
        {
            "open": [99.0, 99.0, 99.0],
            "high": [99.5, 99.5, 99.2],
            "low": [98.5, 97.5, 98.8],
            "close": [99.0, 99.0, 99.1],
        },
        index=idx,
    )
    filled = fill_fade_bars(1, 98.0, 100.0, 96.0, df)
    assert filled is not None
    assert filled.reason == "close"
    assert filled.entry_ts is not None and "09:35" in filled.entry_ts
    assert filled.exit_ts is not None and "09:40" in filled.exit_ts


def test_1230_touch_is_miss_under_1000_cutoff():
    """A 12:25 touch that used to fill under the old 12:30 cutoff is now a miss."""
    idx = pd.DatetimeIndex(
        [
            "2026-09-14 12:25:00",
            "2026-09-14 12:30:00",
            "2026-09-14 15:55:00",
        ],
        tz="America/New_York",
    )
    df = pd.DataFrame(
        {
            "open": [99.0, 99.0, 99.0],
            "high": [99.5, 99.5, 99.2],
            "low": [97.5, 98.8, 98.8],
            "close": [98.5, 99.0, 99.1],
        },
        index=idx,
    )
    assert fill_fade_bars(1, 98.0, 100.0, 96.0, df) is None
