"""Append-only streaming state for session levels (CAUSAL-FEATURE-GRAPH item 5, session levels).

:class:`StreamingSessionLevels` consumes one bar at a time and equals
:func:`features.technical.structure.detect_session_levels` row for row on a chronological series:

- ``asian_high``, ``asian_low``, ``london_high`` and ``london_low`` are the rolling high and low over
  the last ``swing_period`` bars whose local clock time falls in each window, held forward until the
  next in-window bar;
- ``prev_day_close`` is the previous bar's close;
- ``prev_day_high`` and ``prev_day_low`` are the high and low of the previous local calendar date
  that has bars.

The batch function also decides, from the whole history, whether each window has at least
``min_bars_per_session`` bars. That decision is not causal: an early row is null only when the full
series has too few bars in the window. A stream cannot know the future count, so the caller passes
the batch decision as ``asian_enabled`` and ``london_enabled``. The kernel does not infer it. When a
window is disabled, its outputs are NaN on every row, as in the batch.

Bars must be chronological. A bar earlier than the previous one is refused, since the previous-day
values would otherwise be wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, time


def _require_finite(name: str, value: float) -> None:
    """Refuse a non-finite input so missing data is never carried into the level state.

    Args:
        name: Field name used in the error message.
        value: Value to check.

    Raises:
        ValueError: If the value is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite for streaming session levels, got {value!r}")


@dataclass(frozen=True, slots=True)
class SessionLevelValues:
    """Session levels after one bar, NaN where the batch leaves them undefined.

    Attributes:
        asian_high: Rolling Asian-window high, held forward.
        asian_low: Rolling Asian-window low, held forward.
        london_high: Rolling London-window high, held forward.
        london_low: Rolling London-window low, held forward.
        prev_day_close: Close of the previous bar.
        prev_day_high: High of the previous local calendar date.
        prev_day_low: Low of the previous local calendar date.
    """

    asian_high: float
    asian_low: float
    london_high: float
    london_low: float
    prev_day_close: float
    prev_day_high: float
    prev_day_low: float


@dataclass(frozen=True, slots=True)
class StreamingSessionLevels:
    """Streaming session levels matching ``detect_session_levels`` on a chronological series.

    Attributes:
        swing_period: Number of selected in-window observations in each rolling window.
        asian_start: Asian window start, local clock time, inclusive.
        asian_end: Asian window end, local clock time, exclusive; London starts here.
        london_end: London window end, local clock time, exclusive.
        asian_enabled: Whether the batch keeps the Asian levels (its whole-history gate).
        london_enabled: Whether the batch keeps the London levels (its whole-history gate).
        count: Number of bars consumed.
        last_time: Timestamp of the latest bar, or None before the first bar.
        asian_highs: Highs of the last ``swing_period`` Asian-window bars, oldest first.
        asian_lows: Lows of the last ``swing_period`` Asian-window bars, oldest first.
        london_highs: Highs of the last ``swing_period`` London-window bars, oldest first.
        london_lows: Lows of the last ``swing_period`` London-window bars, oldest first.
        asian_high: Last Asian-window output, or None before the first Asian-window bar.
        asian_low: Last Asian-window low output, or None before the first Asian-window bar.
        london_high: Last London-window output, or None before the first London-window bar.
        london_low: Last London-window low output, or None before the first London-window bar.
        last_close: Close of the latest bar, or None before the first bar.
        prior_close: Close of the bar before the latest one, or None before the second bar.
        day: Local calendar date of the latest bar, or None before the first bar.
        day_high: High of the latest date so far.
        day_low: Low of the latest date so far.
        prior_high: High of the previous completed date, or None if there is none.
        prior_low: Low of the previous completed date, or None if there is none.
    """

    swing_period: int
    asian_start: time
    asian_end: time
    london_end: time
    asian_enabled: bool
    london_enabled: bool
    count: int
    last_time: datetime | None
    asian_highs: tuple[float, ...]
    asian_lows: tuple[float, ...]
    london_highs: tuple[float, ...]
    london_lows: tuple[float, ...]
    asian_high: float | None
    asian_low: float | None
    london_high: float | None
    london_low: float | None
    last_close: float | None
    prior_close: float | None
    day: date | None
    day_high: float | None
    day_low: float | None
    prior_high: float | None
    prior_low: float | None

    @classmethod
    def start(
        cls,
        *,
        swing_period: int = 50,
        asian_start: time = time(1, 5),
        asian_end: time = time(9, 0),
        london_end: time = time(16, 30),
        asian_enabled: bool = True,
        london_enabled: bool = True,
    ) -> StreamingSessionLevels:
        """Create an empty session-level state with the batch defaults.

        Args:
            swing_period: Number of in-window observations in each rolling window, at least 1.
            asian_start: Asian window start, local clock time.
            asian_end: Asian window end and London window start, local clock time.
            london_end: London window end, local clock time.
            asian_enabled: The batch's whole-history decision for the Asian window.
            london_enabled: The batch's whole-history decision for the London window.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If swing_period is below 1 or the windows are not ordered.
        """
        if swing_period < 1:
            raise ValueError("swing_period must be at least 1")
        if not asian_start < asian_end < london_end:
            raise ValueError("windows must satisfy asian_start < asian_end < london_end")
        return cls(
            swing_period=swing_period,
            asian_start=asian_start,
            asian_end=asian_end,
            london_end=london_end,
            asian_enabled=asian_enabled,
            london_enabled=london_enabled,
            count=0,
            last_time=None,
            asian_highs=(),
            asian_lows=(),
            london_highs=(),
            london_lows=(),
            asian_high=None,
            asian_low=None,
            london_high=None,
            london_low=None,
            last_close=None,
            prior_close=None,
            day=None,
            day_high=None,
            day_low=None,
            prior_high=None,
            prior_low=None,
        )

    def update(
        self, moment: datetime, high: float, low: float, close: float
    ) -> StreamingSessionLevels:
        """Return the state after one bar.

        Args:
            moment: Bar timestamp; its local wall-clock time and date select the windows.
            high: Bar high, finite.
            low: Bar low, finite and not above high.
            close: Bar close, finite.

        Returns:
            A new snapshot.

        Raises:
            ValueError: If an input is non-finite, the bar has low above high, or the bar is earlier
                than the previous bar.
        """
        _require_finite("high", high)
        _require_finite("low", low)
        _require_finite("close", close)
        if low > high:
            raise ValueError("bar low must not exceed bar high")
        if self.last_time is not None and moment < self.last_time:
            raise ValueError("bars must be chronological for streaming session levels")
        clock = moment.time()
        asian_highs, asian_lows = self.asian_highs, self.asian_lows
        london_highs, london_lows = self.london_highs, self.london_lows
        asian_high, asian_low = self.asian_high, self.asian_low
        london_high, london_low = self.london_high, self.london_low
        if self.asian_start <= clock < self.asian_end:
            asian_highs = _window(asian_highs, high, self.swing_period)
            asian_lows = _window(asian_lows, low, self.swing_period)
            asian_high, asian_low = max(asian_highs), min(asian_lows)
        if self.asian_end <= clock < self.london_end:
            london_highs = _window(london_highs, high, self.swing_period)
            london_lows = _window(london_lows, low, self.swing_period)
            london_high, london_low = max(london_highs), min(london_lows)
        day = moment.date()
        if self.day is None or self.day_high is None or self.day_low is None:
            day_high, day_low = high, low
            prior_high, prior_low = None, None
        elif day == self.day:
            day_high, day_low = max(self.day_high, high), min(self.day_low, low)
            prior_high, prior_low = self.prior_high, self.prior_low
        else:
            prior_high, prior_low = self.day_high, self.day_low
            day_high, day_low = high, low
        return replace(
            self,
            count=self.count + 1,
            last_time=moment,
            asian_highs=asian_highs,
            asian_lows=asian_lows,
            london_highs=london_highs,
            london_lows=london_lows,
            asian_high=asian_high,
            asian_low=asian_low,
            london_high=london_high,
            london_low=london_low,
            last_close=close,
            prior_close=self.last_close,
            day=day,
            day_high=day_high,
            day_low=day_low,
            prior_high=prior_high,
            prior_low=prior_low,
        )

    @property
    def value(self) -> SessionLevelValues | None:
        """Session levels after the consumed bars.

        Returns:
            None before the first bar; otherwise the seven levels, NaN where undefined or disabled.
        """
        if self.count == 0:
            return None
        return SessionLevelValues(
            asian_high=_or_nan(self.asian_high if self.asian_enabled else None),
            asian_low=_or_nan(self.asian_low if self.asian_enabled else None),
            london_high=_or_nan(self.london_high if self.london_enabled else None),
            london_low=_or_nan(self.london_low if self.london_enabled else None),
            prev_day_close=_or_nan(self.prior_close),
            prev_day_high=_or_nan(self.prior_high),
            prev_day_low=_or_nan(self.prior_low),
        )


def _window(values: tuple[float, ...], value: float, size: int) -> tuple[float, ...]:
    """Append one observation and keep the most recent ``size`` of them, oldest first.

    Args:
        values: Current window, oldest first.
        value: New observation.
        size: Window length.

    Returns:
        The updated window.
    """
    return (*values, value)[-size:]


def _or_nan(value: float | None) -> float:
    """Return the value, or NaN when it is None.

    Args:
        value: A level, or None when it is undefined.

    Returns:
        The float value, or NaN.
    """
    return math.nan if value is None else value


__all__ = ["SessionLevelValues", "StreamingSessionLevels"]
