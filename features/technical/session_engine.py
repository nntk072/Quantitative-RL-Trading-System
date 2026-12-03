"""Engine selection for session levels (CAUSAL-FEATURE-GRAPH items 5 and 7).

``engine="batch"`` is :func:`features.technical.structure.detect_session_levels`, the reference.
``engine="streaming"`` runs :class:`features.technical.streaming_levels.StreamingSessionLevels` over the
bars and takes the batch whole-history ``min_bars_per_session`` decisions as inputs. Those decisions use
the same clock masks and count as the batch, and they are not changed here.

The streamed kernel is finite-only, so the streamed engine runs the batch function instead whenever the
input is not streamable: any NaN or NaT in the frame or index, a non-chronological index, an empty frame,
or session windows the kernel does not accept. The output is therefore the batch output for every input.
"""

from __future__ import annotations

from datetime import time
from typing import Any

import numpy as np
import pandas as pd

from features.technical.streaming_levels import StreamingSessionLevels
from features.technical.structure import detect_session_levels

SESSION_ENGINES: tuple[str, ...] = ("batch", "streaming")
SESSION_LEVEL_COLUMNS: tuple[str, ...] = (
    "asian_high",
    "asian_low",
    "london_high",
    "london_low",
    "prev_day_close",
    "prev_day_high",
    "prev_day_low",
)


def checked_session_engine(engine: str) -> str:
    """Return the engine name if it is known.

    Args:
        engine: ``"batch"`` or ``"streaming"``.

    Returns:
        The same name.

    Raises:
        ValueError: If the engine is unknown.
    """
    if engine not in SESSION_ENGINES:
        raise ValueError(f"unknown session engine {engine!r}; expected one of {SESSION_ENGINES}")
    return engine


def _windows(asian_start: str, asian_end: str, london_end: str) -> tuple[time, time, time] | None:
    """Return the three window times, or None when the kernel would refuse them.

    Args:
        asian_start: Asian window start, HH:MM.
        asian_end: Asian window end, HH:MM; London starts here.
        london_end: London window end, HH:MM.

    Returns:
        ``(asian_start, asian_end, london_end)`` as times, or None unless they are strictly ordered.
    """
    start = pd.Timestamp(f"2000-01-01 {asian_start}").time()
    end = pd.Timestamp(f"2000-01-01 {asian_end}").time()
    london = pd.Timestamp(f"2000-01-01 {london_end}").time()
    if not start < end < london:
        return None
    return start, end, london


def _streamable(
    df: pd.DataFrame, swing_period: int, windows: tuple[time, time, time] | None
) -> bool:
    """Return True when the streamed kernel accepts this input and matches the batch exactly.

    Args:
        df: Input bars.
        swing_period: Rolling window length in selected observations.
        windows: Window times from :func:`_windows`, or None when they are not ordered.

    Returns:
        False for any NaN or NaT, an empty frame, a non-chronological index, an index that is not a
        DatetimeIndex, a swing period below 1, or unordered windows.
    """
    if windows is None or swing_period < 1 or len(df) == 0:
        return False
    if not isinstance(df.index, pd.DatetimeIndex):
        return False
    if bool(np.asarray(df.isna()).any()) or bool(np.asarray(df.index.isna()).any()):
        return False
    return bool(df.index.is_monotonic_increasing)


def _gates(
    index: pd.DatetimeIndex, windows: tuple[time, time, time], min_bars_per_session: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the causal per-row Asian and London gates, with the batch's clock masks.

    A row is enabled once its window has at least ``min_bars_per_session`` matching bars up to and
    including that row. The gate uses past bars only, as the batch function does.

    Args:
        index: Bar index.
        windows: Asian start, Asian end and London end times.
        min_bars_per_session: Minimum matching observations for each window.

    Returns:
        ``(asian_enabled, london_enabled)`` as boolean arrays on ``index``.
    """
    start, end, london_end = windows
    clock = index.time
    asian_seen = np.cumsum((clock >= start) & (clock < end))
    london_seen = np.cumsum((clock >= end) & (clock < london_end))
    return asian_seen >= min_bars_per_session, london_seen >= min_bars_per_session


def _streamed(
    df: pd.DataFrame,
    windows: tuple[time, time, time],
    swing_period: int,
    min_bars_per_session: int,
) -> pd.DataFrame:
    """Run the session kernel over the bars and return the seven batch columns.

    Args:
        df: Streamable bars (finite, chronological, DatetimeIndex).
        windows: Asian start, Asian end and London end times.
        swing_period: Rolling window length in selected observations.
        min_bars_per_session: Minimum matching observations for each window.

    Returns:
        Frame on ``df.index`` with the columns of ``detect_session_levels``.
    """
    index = pd.DatetimeIndex(df.index)
    asian_enabled, london_enabled = _gates(index, windows, min_bars_per_session)
    state = StreamingSessionLevels.start(
        swing_period=swing_period,
        asian_start=windows[0],
        asian_end=windows[1],
        london_end=windows[2],
        asian_enabled=True,
        london_enabled=True,
    )
    out = np.empty((len(df), len(SESSION_LEVEL_COLUMNS)), dtype=float)
    for t, (moment, high, low, close) in enumerate(
        zip(index, df["high"], df["low"], df["close"], strict=True)
    ):
        state = state.update(
            pd.Timestamp(moment).to_pydatetime(), float(high), float(low), float(close)
        )
        value = state.value
        assert value is not None
        out[t] = (
            value.asian_high,
            value.asian_low,
            value.london_high,
            value.london_low,
            value.prev_day_close,
            value.prev_day_high,
            value.prev_day_low,
        )
    # Causal gates: a window's level columns are NaN until its gate row (see _gates).
    out[~asian_enabled, 0:2] = np.nan
    out[~london_enabled, 2:4] = np.nan
    return pd.DataFrame(out, columns=list(SESSION_LEVEL_COLUMNS), index=df.index)


def session_level_frame(
    df: pd.DataFrame,
    *,
    engine: str = "batch",
    asian_start: str = "01:05",
    asian_end: str = "09:00",
    london_end: str = "16:30",
    swing_period: int = 50,
    min_bars_per_session: int = 10,
) -> pd.DataFrame:
    """Return the session levels from the selected engine, equal to the batch output for every input.

    The batch engine calls :func:`detect_session_levels` with these arguments. The streaming engine runs
    the streamed kernel when the input is streamable and otherwise calls the batch function.

    Args:
        df: OHLC(V) frame with a DatetimeIndex.
        engine: ``"batch"`` (reference) or ``"streaming"``.
        asian_start: Asian window start, HH:MM.
        asian_end: Asian window end, HH:MM; London starts here.
        london_end: London window end, HH:MM.
        swing_period: Rolling window length in selected observations.
        min_bars_per_session: Minimum matching observations for each window.

    Returns:
        The seven session-level columns of ``detect_session_levels`` on the index of ``df``.

    Raises:
        ValueError: If the engine is unknown.
    """
    checked_session_engine(engine)
    windows = _windows(asian_start, asian_end, london_end)
    if engine == "batch" or not _streamable(df, swing_period, windows):
        return detect_session_levels(
            df,
            asian_start=asian_start,
            asian_end=asian_end,
            london_end=london_end,
            swing_period=swing_period,
            min_bars_per_session=min_bars_per_session,
        )[list(SESSION_LEVEL_COLUMNS)]
    assert windows is not None
    return _streamed(df, windows, swing_period, min_bars_per_session)


__all__ = [
    "SESSION_ENGINES",
    "SESSION_LEVEL_COLUMNS",
    "checked_session_engine",
    "session_level_frame",
]
