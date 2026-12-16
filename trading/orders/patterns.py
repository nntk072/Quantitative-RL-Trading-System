"""Trade-pattern allow-list: causal H1 trend and M15 ATR context, and pattern matching.

A pattern is a mapping over ``PATTERN_KEYS``; a missing key matches any value.
``stop_atr`` is a ``[lo, hi)`` band of stop distance in M15 ATR units, where a
null ``hi`` means no upper bound. Sessions follow the America/Chicago clock:
first before 10:30, middle from 10:30 to before 13:00, last from 13:00.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd

PATTERN_KEYS = frozenset({"setup", "timeframe", "direction", "session", "h1_trend", "stop_atr"})
SESSION_TIMEZONE = "America/Chicago"
_CHICAGO = ZoneInfo(SESSION_TIMEZONE)
_DIRECTIONS = {"long": 1, "short": -1}
_SESSIONS = frozenset({"first", "middle", "last"})
_H1_SIDES = frozenset({"with", "against"})
_FIRST_SESSION_END_MIN = 10 * 60 + 30
_LAST_SESSION_START_MIN = 13 * 60
_H1_EMA_SPAN = 50
_M15_ATR_ALPHA = 1.0 / 14.0
_M15_ATR_MIN_PERIODS = 14


def _utc_index(bar_index_utc: Any) -> pd.DatetimeIndex:
    """Return the bar index as a UTC DatetimeIndex; naive stamps are read as UTC.

    Args:
        bar_index_utc: M1 bar open times.

    Returns:
        The index in UTC.
    """
    index = pd.DatetimeIndex(bar_index_utc)
    return index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")


def _completed(index: pd.DatetimeIndex, high: Any, low: Any, close: Any, freq: str) -> pd.DataFrame:
    """Return completed ``freq`` bars stamped with their close time (start + freq).

    Args:
        index: M1 bar open times.
        high: M1 highs.
        low: M1 lows.
        close: M1 closes.
        freq: Higher bar length, for example ``1h``.

    Returns:
        Completed higher bars indexed by close time.
    """
    frame = pd.DataFrame({"high": high, "low": low, "close": close}, index=index)
    bars = frame.resample(freq).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    return bars.set_axis(bars.index + pd.Timedelta(freq))


def _visible(series: pd.Series, index: pd.DatetimeIndex) -> npt.NDArray[np.float64]:
    """Latest value whose close time is at or before each bar time; NaN before the first.

    Args:
        series: Values indexed by their close time.
        index: M1 bar open times.

    Returns:
        One value per M1 bar.
    """
    if len(series) == 0:
        return np.full(len(index), np.nan)
    k = series.index.searchsorted(index, side="right") - 1
    values = series.to_numpy(float)
    return np.where(k >= 0, values[np.maximum(k, 0)], np.nan)


def pattern_context(
    bar_index_utc: Any, high: Any, low: Any, close: Any
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return ``(h1_trend, atr_m15)`` aligned to each M1 bar, using only closed higher bars.

    ``h1_trend`` is the sign of the last completed H1 close minus its EMA-50;
    ``atr_m15`` is the Wilder-style ATR-14 of completed M15 bars.

    Args:
        bar_index_utc: M1 bar open times.
        high: M1 highs.
        low: M1 lows.
        close: M1 closes.

    Returns:
        H1 trend sign and M15 ATR, one value per M1 bar.
    """
    index = _utc_index(bar_index_utc)
    h1 = _completed(index, high, low, close, "1h")
    m15 = _completed(index, high, low, close, "15min")
    h1_gap = (
        h1.close - h1.close.ewm(span=_H1_EMA_SPAN, adjust=False, min_periods=_H1_EMA_SPAN).mean()
    )
    prev_close = m15.close.shift()
    true_range = pd.concat(
        [m15.high - m15.low, (m15.high - prev_close).abs(), (m15.low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.ewm(
        alpha=_M15_ATR_ALPHA, adjust=False, min_periods=_M15_ATR_MIN_PERIODS
    ).mean()
    return np.sign(_visible(h1_gap, index)), _visible(atr, index)


def session_of(time: datetime | pd.Timestamp) -> str:
    """Return ``first``, ``middle`` or ``last`` for a tz-aware time on the Chicago clock.

    Args:
        time: Timezone-aware decision time.

    Returns:
        The session label: ``first`` before 10:30, ``middle`` from 10:30 to
        before 13:00, ``last`` from 13:00 (America/Chicago).

    Raises:
        ValueError: If ``time`` is timezone-naive.
    """
    stamp = pd.Timestamp(time)
    if stamp.tzinfo is None:
        raise ValueError("pattern time must be timezone-aware")
    local = stamp.tz_convert(_CHICAGO)
    minutes = local.hour * 60 + local.minute
    if minutes < _FIRST_SESSION_END_MIN:
        return "first"
    if minutes < _LAST_SESSION_START_MIN:
        return "middle"
    return "last"


def _finite(value: Any) -> bool:
    """Return whether ``value`` converts to a finite float.

    Args:
        value: Candidate number.

    Returns:
        True when the value converts to a finite float.
    """
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate_trade_patterns(
    patterns: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], ...]:
    """Validate configured patterns and normalise their values; unknown keys raise.

    Args:
        patterns: Configured pattern mappings.

    Returns:
        The normalised patterns: ``timeframe`` upper-cased, ``setup`` as text,
        and ``stop_atr`` as a ``(lo, hi)`` float pair with ``hi`` possibly ``None``.

    Raises:
        ValueError: If a pattern is not a mapping, has a key outside
            ``PATTERN_KEYS``, or has an invalid ``direction``, ``session``,
            ``h1_trend`` or ``stop_atr`` (``lo`` must be finite and ``hi``
            null or finite and strictly greater than ``lo``).
    """
    normalized: list[dict[str, Any]] = []
    for raw in patterns or ():
        if not isinstance(raw, Mapping):
            raise ValueError(f"trade pattern must be a mapping, got {type(raw).__name__}")
        unknown = sorted(set(raw) - PATTERN_KEYS)
        if unknown:
            raise ValueError(
                f"unknown trade pattern keys {unknown}; allowed {sorted(PATTERN_KEYS)}"
            )
        pattern = dict(raw)
        if "setup" in pattern:
            pattern["setup"] = str(pattern["setup"])
        if "timeframe" in pattern:
            pattern["timeframe"] = str(pattern["timeframe"]).upper()
        if "direction" in pattern and pattern["direction"] not in _DIRECTIONS:
            raise ValueError(
                f"trade pattern direction must be long or short: {pattern['direction']!r}"
            )
        if "session" in pattern and pattern["session"] not in _SESSIONS:
            raise ValueError(
                f"trade pattern session must be first, middle or last: {pattern['session']!r}"
            )
        if "h1_trend" in pattern and pattern["h1_trend"] not in _H1_SIDES:
            raise ValueError(
                f"trade pattern h1_trend must be with or against: {pattern['h1_trend']!r}"
            )
        if "stop_atr" in pattern:
            band = pattern["stop_atr"]
            if isinstance(band, str) or not isinstance(band, Sequence) or len(band) != 2:
                raise ValueError(f"trade pattern stop_atr must be [lo, hi]: {band!r}")
            lo, hi = band
            if not _finite(lo) or (hi is not None and not (_finite(hi) and float(hi) > float(lo))):
                raise ValueError(
                    f"trade pattern stop_atr needs finite lo < hi (or null hi): {band!r}"
                )
            pattern["stop_atr"] = (float(lo), None if hi is None else float(hi))
        normalized.append(pattern)
    return tuple(normalized)


def _pattern_matches(
    pattern: Mapping[str, Any],
    *,
    setup: str | None,
    timeframe: str | None,
    direction: int,
    session: str,
    side: str,
    stop_ratio: float | None,
    check_stop: bool,
) -> bool:
    """Return whether one normalised pattern matches the trade's known keys.

    Args:
        pattern: Normalised pattern mapping.
        setup: Setup idea id of the trade.
        timeframe: Setup timeframe of the trade.
        direction: +1 for long, -1 for short.
        session: Session label of the decision time.
        side: ``with`` or ``against`` relative to the H1 trend.
        stop_ratio: Stop distance in M15 ATR units, or None when unknown.
        check_stop: Whether ``stop_atr`` clauses are evaluated.

    Returns:
        True when every key the pattern lists matches.
    """
    if "setup" in pattern and pattern["setup"] != setup:
        return False
    if "timeframe" in pattern and pattern["timeframe"] != str(timeframe).upper():
        return False
    if "direction" in pattern and _DIRECTIONS[pattern["direction"]] != direction:
        return False
    if "session" in pattern and pattern["session"] != session:
        return False
    if "h1_trend" in pattern and pattern["h1_trend"] != side:
        return False
    if check_stop and "stop_atr" in pattern:
        lo, hi = pattern["stop_atr"]
        if stop_ratio is None or stop_ratio < lo or (hi is not None and stop_ratio >= hi):
            return False
    return True


def _trade_side(direction: int, h1_trend: float) -> str:
    """Return ``with`` when the H1 trend equals the trade direction, else ``against``.

    Args:
        direction: +1 for long, -1 for short.
        h1_trend: Sign of the last completed H1 trend; NaN counts as against.

    Returns:
        ``with`` or ``against``.
    """
    return "with" if h1_trend == direction else "against"


def pattern_allowed(
    patterns: Sequence[Mapping[str, Any]] | None,
    *,
    setup: str | None,
    timeframe: str | None,
    direction: int,
    time: datetime | pd.Timestamp,
    h1_trend: float,
    stop_distance: float,
    atr_m15: float,
) -> bool:
    """Return whether a trade matches at least one configured pattern.

    ``direction`` is +1 for long and -1 for short. ``h1_trend`` counts as "with"
    only when equal to ``direction``; otherwise it is "against" (NaN included).
    A non-finite or non-positive ATR never matches a pattern using ``stop_atr``.

    Args:
        patterns: Configured pattern mappings; an empty sequence allows nothing.
        setup: Setup idea id of the trade.
        timeframe: Setup timeframe of the trade.
        direction: +1 for long, -1 for short.
        time: Timezone-aware decision time.
        h1_trend: Sign of the last completed H1 trend.
        stop_distance: Entry-to-stop distance in price units.
        atr_m15: Last completed M15 ATR in price units.

    Returns:
        True when at least one pattern matches every key it lists. A
        ``stop_atr`` band is the half-open interval ``[lo, hi)`` in M15 ATR units.

    Raises:
        ValueError: If ``direction`` is not ``+1`` or ``-1``, ``time`` is
            timezone-naive, or ``patterns`` fail validation.
    """
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    session = session_of(time)
    side = _trade_side(direction, h1_trend)
    ratio = None
    if _finite(stop_distance) and _finite(atr_m15) and float(atr_m15) > 0.0:
        ratio = float(stop_distance) / float(atr_m15)
    return any(
        _pattern_matches(
            pattern,
            setup=setup,
            timeframe=timeframe,
            direction=direction,
            session=session,
            side=side,
            stop_ratio=ratio,
            check_stop=True,
        )
        for pattern in validate_trade_patterns(patterns)
    )


def pattern_possible_before_stop(
    patterns: Sequence[Mapping[str, Any]] | None,
    *,
    setup: str | None,
    timeframe: str | None,
    direction: int,
    time: datetime | pd.Timestamp,
    h1_trend: float,
) -> bool:
    """Return whether a trade could match a pattern once its stop distance is known.

    Uses the same matching as ``pattern_allowed`` for setup, timeframe, direction,
    session and H1 trend, and ignores ``stop_atr`` clauses. It is therefore a
    necessary condition for ``pattern_allowed``: a False result means the order
    check will refuse the trade for any stop.

    Args:
        patterns: Configured pattern mappings; an empty sequence allows nothing.
        setup: Setup idea id of the candidate.
        timeframe: Setup timeframe of the candidate.
        direction: +1 for long, -1 for short.
        time: Timezone-aware decision time.
        h1_trend: Sign of the last completed H1 trend.

    Returns:
        True when at least one pattern matches every stop-independent key it lists.

    Raises:
        ValueError: If ``direction`` is not ``+1`` or ``-1``, ``time`` is
            timezone-naive, or ``patterns`` fail validation.
    """
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    session = session_of(time)
    side = _trade_side(direction, h1_trend)
    return any(
        _pattern_matches(
            pattern,
            setup=setup,
            timeframe=timeframe,
            direction=direction,
            session=session,
            side=side,
            stop_ratio=None,
            check_stop=False,
        )
        for pattern in validate_trade_patterns(patterns)
    )


def pattern_stop_bands(
    patterns: Sequence[Mapping[str, Any]] | None,
    *,
    setup: str | None,
    timeframe: str | None,
    direction: int,
    time: datetime | pd.Timestamp,
    h1_trend: float,
    atr_m15: float,
) -> list[tuple[float, float | None]]:
    """Return allowed stop-distance intervals ``(lo, hi)`` in price units for a bar/candidate.

    Args:
        patterns: Configured pattern mappings; an empty sequence allows nothing.
        setup: Setup idea id of the trade.
        timeframe: Setup timeframe of the trade.
        direction: +1 for long, -1 for short.
        time: Timezone-aware decision time.
        h1_trend: Sign of the last completed H1 trend.
        atr_m15: Last completed M15 ATR in price units.

    Returns:
        List of ``(lo_dist, hi_dist)`` intervals in price units (``hi_dist`` is ``None`` when unbounded).
    """
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    session = session_of(time)
    side = _trade_side(direction, h1_trend)
    atr_valid = _finite(atr_m15) and float(atr_m15) > 0.0
    atr = float(atr_m15) if atr_valid else 0.0
    bands: list[tuple[float, float | None]] = []
    for pattern in validate_trade_patterns(patterns):
        if _pattern_matches(
            pattern,
            setup=setup,
            timeframe=timeframe,
            direction=direction,
            session=session,
            side=side,
            stop_ratio=None,
            check_stop=False,
        ):
            if "stop_atr" not in pattern:
                bands.append((0.0, None))
            elif atr_valid:
                lo, hi = pattern["stop_atr"]
                bands.append((float(lo) * atr, None if hi is None else float(hi) * atr))
    return bands
