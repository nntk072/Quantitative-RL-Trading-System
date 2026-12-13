"""Canonical ordering and provenance for market-reference timeframes."""

from __future__ import annotations

TIMEFRAME_ORDER = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H2", "H4", "D1", "W1")


def normalize_timeframe(timeframe: str) -> str:
    """Return the canonical uppercase timeframe label.

    Args:
        timeframe: Timeframe label in any case, such as ``"h1"``.

    Returns:
        ``str(timeframe).upper()``; membership in ``TIMEFRAME_ORDER`` is not checked.
    """
    return str(timeframe).upper()


def timeframe_index(timeframe: str) -> int:
    """Return the configured chronology rank for a timeframe label.

    Args:
        timeframe: Timeframe label in any case.

    Returns:
        Position of the normalized label in ``TIMEFRAME_ORDER`` (``M1`` is 0).

    Raises:
        ValueError: If the label is not in ``TIMEFRAME_ORDER``.
    """
    return TIMEFRAME_ORDER.index(normalize_timeframe(timeframe))


def reference_timeframe(reference_name: str) -> str:
    """Infer a reference's timeframe from its canonical source name.

    Only the part before the first ``|`` is read. A leading ``<TF>_`` selects
    that timeframe; previous-day names map to ``D1``, previous-week names to
    ``W1``, and Asian/London session levels to ``D1`` so they can be ordered.

    Args:
        reference_name: Canonical reference name, optionally with a ``|`` suffix.

    Returns:
        A label from ``TIMEFRAME_ORDER``; ``"M1"`` when no prefix matches.
    """
    head = str(reference_name).split("|", 1)[0]
    for timeframe in TIMEFRAME_ORDER:
        if head.startswith(f"{timeframe}_"):
            return timeframe
    if head.startswith(("prev_day_", "ctx_prev_day_", "yesterday_")):
        return "D1"
    if head.startswith(("lastweek_", "ctx_prev_week_")):
        return "W1"
    if head.startswith(("asian_", "london_")):
        return "D1"
    return "M1"


def source_timeframe(reference_name: str) -> str:
    """Return a candle timeframe, leaving session/day references unlabelled.

    Reporting uses this distinction because session highs/lows have no single
    candle timeframe. Candidate eligibility uses :func:`reference_timeframe`,
    which assigns those references to their calendar timeframe for ordering.

    Args:
        reference_name: Canonical reference name, optionally with a ``|`` suffix.

    Returns:
        ``""`` for an empty name and for Asian, London, ``prev_day_``, and
        ``ctx_prev_week_`` references; otherwise ``reference_timeframe(reference_name)``.
    """
    head = str(reference_name).split("|", 1)[0]
    if not head:
        return ""
    if head.startswith(("asian_", "london_", "prev_day_", "ctx_prev_week_")):
        return ""
    return reference_timeframe(reference_name)


def reference_timeframe_index(reference_name: str) -> int:
    """Return the chronology rank for a named market reference.

    Args:
        reference_name: Canonical reference name, optionally with a ``|`` suffix.

    Returns:
        Position in ``TIMEFRAME_ORDER`` of ``reference_timeframe(reference_name)``.
    """
    return timeframe_index(reference_timeframe(reference_name))
