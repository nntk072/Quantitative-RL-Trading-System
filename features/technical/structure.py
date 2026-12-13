"""Causal swing high/low structure features for SL/TP pricing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.technical.swings import (
    MAX_RETAINED_LEVELS,
    TIMEFRAME_CONFIG,
    classify_structure,
    detect_pivots,
    detect_swings,
    recent_unswept_swing_candidates,
    retained_swing_levels,
    swing_features,
)
from market_data.transforms.sessions import get_session

__all__ = [
    "MAX_RETAINED_LEVELS",
    "TIMEFRAME_CONFIG",
    "classify_structure",
    "detect_pivots",
    "detect_session_levels",
    "detect_swings",
    "get_session",
    "recent_unswept_swing_candidates",
    "retained_swing_levels",
    "structure_levels",
    "swing_features",
]


def structure_levels(
    bars: pd.DataFrame,
    swing_period: int = 5,
    atr_mult: float = 0.0,
    *,
    retained_max: int = MAX_RETAINED_LEVELS,
    swing_candidate_count: int = 1,
    price_increment: float | None = None,
    confirmation_delay_ms: int = 0,
    swings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute causal swing price levels for structure-based SL/TP.

    Thin wrapper over :func:`detect_pivots` / :func:`detect_swings`. Default
    ``atr_mult=0`` accepts every confirmed fractal so SL/TP and liquidity
    keep fractal timing; pass a positive multiplier for ATR zigzag filtering.

    ``last_swing_high`` / ``last_swing_low`` keep their existing legacy meaning
    (the most recent accepted zigzag point per side) and are unchanged for
    backward compatibility. The new ``retained_swing_highs`` /
    ``retained_swing_lows`` columns expose every currently-unswept confirmed
    level per side, which can legitimately diverge from ``last_swing_*`` once
    a swing is swept.

    Args:
        bars: OHLC DataFrame with high/low/close and a DatetimeIndex.
        swing_period: Bars on each side of the fractal (left = right).
        atr_mult: Zigzag reversal in ATR units; 0 accepts on confirmation.
        retained_max: Cap on retained unswept levels per side.
        swing_candidate_count: Add up to this many recent, distinct, unswept
            confirmed swings per side. The default preserves the legacy schema.
        price_increment: Optional instrument tick size for candidate deduplication.
        confirmation_delay_ms: Duration from the left-labeled source bar to its
            completed-bar confirmation instant.
        swings: Precomputed swing frame of ``bars`` with fractal settings ``swing_period`` on both
            sides and the same ``atr_mult``, from either swing engine. None computes the batch
            definition here.

    Returns:
        Frame with ``last_swing_*`` (legacy) plus retained-set and compact
        derived columns.
    """
    if swings is None:
        pivots = detect_pivots(bars, left=swing_period, right=swing_period)
        swings = detect_swings(bars, pivots, atr_mult=atr_mult)
    times = np.asarray(bars.index, dtype="datetime64[ns]")
    loc_h = swings["swing_high_location"].to_numpy(dtype=float)
    loc_l = swings["swing_low_location"].to_numpy(dtype=float)
    sh_times = np.full(len(bars), np.datetime64("NaT"), dtype="datetime64[ns]")
    sl_times = np.full(len(bars), np.datetime64("NaT"), dtype="datetime64[ns]")
    for i, loc in enumerate(loc_h):
        if np.isfinite(loc):
            sh_times[i] = times[int(loc)]
    for i, loc in enumerate(loc_l):
        if np.isfinite(loc):
            sl_times[i] = times[int(loc)]
    base = {
        "last_swing_high": swings["swing_high_extreme"].to_numpy(dtype=float),
        "last_swing_low": swings["swing_low_extreme"].to_numpy(dtype=float),
        "last_swing_high_time": pd.Series(sh_times, index=bars.index, dtype=bars.index.dtype),
        "last_swing_low_time": pd.Series(sl_times, index=bars.index, dtype=bars.index.dtype),
    }
    retained = {
        str(k): list(v)
        for k, v in retained_swing_levels(swings, bars, max_levels=retained_max)
        .to_dict("list")
        .items()
    }
    base.update(retained)
    result = pd.DataFrame(base, index=bars.index)
    if swing_candidate_count > 1:
        result = pd.concat(
            [
                result,
                recent_unswept_swing_candidates(
                    swings,
                    bars,
                    count=swing_candidate_count,
                    price_increment=price_increment,
                    confirmation_delay_ms=confirmation_delay_ms,
                ),
            ],
            axis=1,
        )
    return result


def _causal_session_gate(
    mask: np.ndarray[Any, Any], idx: pd.DatetimeIndex, min_bars: int
) -> pd.Series:
    """Return, per row, whether the window has at least ``min_bars`` matching bars so far.

    Args:
        mask: Boolean clock mask of the window, aligned with ``idx``.
        idx: Bar index.
        min_bars: Minimum matching observations before the window's level is emitted.

    Returns:
        Boolean series on ``idx``: True from the row that completes the minimum onward.
    """
    seen = np.cumsum(np.asarray(mask, dtype=np.int64))
    return pd.Series(seen >= min_bars, index=idx)


def detect_session_levels(
    df: pd.DataFrame,
    asian_start: str = "01:05",
    asian_end: str = "09:00",
    london_end: str = "16:30",
    swing_period: int = 50,
    min_bars_per_session: int = 10,
) -> pd.DataFrame:
    """Detect Asian High/Low and London High/Low from pre-NY data.

    Selects all rows whose clock time falls in each configured window, then
    applies a rolling high/low over that pooled sequence across the supplied
    history. The result is forward-filled onto the full index. This is a
    time-of-day rolling contract, not a per-calendar-session running range.

    Args:
        df (pd.DataFrame): OHLCV DataFrame with timezone-aware DatetimeIndex.
            Required columns: ['open', 'high', 'low', 'close', 'volume']
        asian_start (str): Asian session start time (HH:MM format, UTC+3)
        asian_end (str): Asian session end time (HH:MM format, UTC+3)
        london_end (str): London session end time (HH:MM format, UTC+3)
        swing_period: Number of selected time-of-day observations in the rolling
            high/low window.
        min_bars_per_session: Minimum number of matching observations across the
            supplied history before the corresponding level series is emitted.

    Returns:
        pd.DataFrame: Same index as input, with added columns:
            - asian_high: Rolling high over selected Asian-time observations
            - asian_low: Rolling low over selected Asian-time observations
            - london_high: Rolling high over selected London-time observations
            - london_low: Rolling low over selected London-time observations
            - prev_day_close: Previous input row's close price
            - prev_day_high: Previous calendar day's high price
            - prev_day_low: Previous calendar day's low price
    """
    df = df.copy()
    idx = df.index
    assert isinstance(idx, pd.DatetimeIndex), "Index must be DatetimeIndex"

    asian_start_time = pd.Timestamp(f"2000-01-01 {asian_start}").time()
    asian_end_time = pd.Timestamp(f"2000-01-01 {asian_end}").time()
    london_end_time = pd.Timestamp(f"2000-01-01 {london_end}").time()

    asian_mask = (idx.time >= asian_start_time) & (idx.time < asian_end_time)
    london_mask = (idx.time >= asian_end_time) & (idx.time < london_end_time)

    result = pd.DataFrame(index=idx)

    # Causal session gate (AGENTS.md causality invariant): a window's level is emitted on a row
    # only once that window has at least min_bars_per_session matching bars up to that row. The
    # count uses past bars only, so an early row never depends on later bars.
    asian_data = df[asian_mask].copy()
    asian_high = asian_data["high"].rolling(swing_period, min_periods=1).max()
    asian_low = asian_data["low"].rolling(swing_period, min_periods=1).min()
    asian_enabled = _causal_session_gate(asian_mask, idx, min_bars_per_session)
    result["asian_high"] = asian_high.reindex(idx).ffill().where(asian_enabled)
    result["asian_low"] = asian_low.reindex(idx).ffill().where(asian_enabled)

    london_data = df[london_mask].copy()
    london_high = london_data["high"].rolling(swing_period, min_periods=1).max()
    london_low = london_data["low"].rolling(swing_period, min_periods=1).min()
    london_enabled = _causal_session_gate(london_mask, idx, min_bars_per_session)
    result["london_high"] = london_high.reindex(idx).ffill().where(london_enabled)
    result["london_low"] = london_low.reindex(idx).ffill().where(london_enabled)

    prev_close = df["close"].shift(1)
    result["prev_day_close"] = prev_close

    # Previous day's high/low (causal: only uses completed prior calendar days). The daily
    # series is keyed by date, so each row looks up its own date. Reindexing the date keys
    # against a DatetimeIndex never matches for tz-aware indexes, which left these null.
    idx_dt = pd.DatetimeIndex(df.index)
    row_dates = pd.Series(idx_dt.date, index=idx)
    daily_high = df["high"].groupby(idx_dt.date).max()
    daily_low = df["low"].groupby(idx_dt.date).min()
    result["prev_day_high"] = row_dates.map(daily_high.shift(1))
    result["prev_day_low"] = row_dates.map(daily_low.shift(1))

    result = result.ffill()

    return result
