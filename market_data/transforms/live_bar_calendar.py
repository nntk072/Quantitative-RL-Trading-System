"""Verify live bar grids against a pinned, source-specific session calendar."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from configuration.paths import repository_root
from market_data.transforms.align import _TIMEFRAME_DURATION, timeframe_close_times


def _utc(value: Any) -> pd.Timestamp:
    """Parse an explicit timezone-aware timestamp as UTC.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Timezone-aware UTC timestamp.
    """
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("live calendar requires timezone-aware timestamps")
    return stamp.tz_convert("UTC")


def _load_calendar(pin: Any, *, symbol: str, root: Path) -> dict[str, Any]:
    """Read and authenticate the exact calendar bytes named by the source pin.

    Args:
        pin: Source calendar identity and expected digest.
        symbol: Instrument symbol for the paper or market-data operation.
        root: Repository root containing the registered artifacts.

    Returns:
        Authenticated calendar document.
    """
    if not pin.get("calendar_path") or not pin.get("calendar_sha256"):
        raise ValueError("a pinned live source calendar is required")
    path = Path(str(pin["calendar_path"])).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("live source calendar is missing or too large")
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != pin["calendar_sha256"]:
        raise ValueError("live source calendar identity differs")
    calendar = json.loads(contents)
    if not isinstance(calendar, dict):
        raise ValueError("live source calendar must be a mapping")
    identity = {"symbol": symbol, **{key: pin[key] for key in ("provider", "feed_id", "clock")}}
    if calendar.get("schema") != "live-bar-calendar-v1" or any(
        calendar.get(key) != value for key, value in identity.items()
    ):
        raise ValueError("live source calendar identity differs")
    return calendar


def live_source_contract(
    cfg: Any,
    root: Path,
    *,
    require_live: bool = False,
    first: pd.Timestamp | None = None,
    cutoff: pd.Timestamp | None = None,
) -> dict[str, str] | None:
    """Resolve the approved source identity and validate calendar coverage and structure.

    Args:
        cfg: Resolved configuration used by the caller.
        root: Repository root containing the registered artifacts.
        require_live: Whether the source must satisfy the live source contract.
        first: First timestamp requiring calendar coverage.
        cutoff: Latest timestamp available to the operation.

    Returns:
        Approved source identity, or None when unavailable.
    """
    pin = cfg.features.get("live_source") or {}
    fields = ("provider", "feed_id", "clock", "calendar_path", "calendar_sha256")
    if not any(pin.get(key) for key in fields):
        if require_live:
            raise ValueError("promoted live source is not approved")
        return None
    if (
        not all(isinstance(pin.get(key), str) and pin[key] for key in fields)
        or pin["clock"] != "utc_open"
    ):
        raise ValueError("complete live source identity is required")
    symbol = str(cfg.data.primary)
    calendar = _load_calendar(pin, symbol=symbol, root=root)
    start, end = _utc(calendar["coverage_start"]), _utc(calendar["coverage_end"])
    if (
        not start < end
        or (first is not None and _utc(first) < start)
        or (cutoff is not None and _utc(cutoff) > end)
    ):
        raise ValueError("live source calendar coverage is insufficient")
    previous = start
    for segment in calendar["segments"]:
        opened, closed = _utc(segment["open"]), _utc(segment["close"])
        if not start <= opened < closed <= end or opened < previous or not segment.get("anchors"):
            raise ValueError("live source calendar segments are invalid")
        for tf, anchor in segment["anchors"].items():
            if tf not in _TIMEFRAME_DURATION:
                raise ValueError("unsupported live calendar timeframe")
            _utc(anchor)
        previous = closed
    return {
        "symbol": symbol,
        **{key: str(pin[key]) for key in ("provider", "feed_id", "clock", "calendar_sha256")},
    }


def expected_live_opens(
    pin: Any,
    *,
    symbol: str,
    timeframe: str,
    first: pd.Timestamp,
    cutoff: pd.Timestamp,
    config: Any,
    root: Path | None = None,
) -> pd.DatetimeIndex:
    """Return all expected opens through cutoff using an independently pinned calendar.

    The calendar declares complete coverage and explicit trading segments, including
    holidays and breaks. Each segment declares the source's bar-grid anchor per
    timeframe. Missing coverage or an unsupported grid fails closed.

    Args:
        pin: Source calendar identity and expected digest.
        symbol: Instrument symbol for the paper or market-data operation.
        timeframe: Bar interval used for the source observations.
        first: First timestamp requiring calendar coverage.
        cutoff: Latest timestamp available to the operation.
        config: Configuration or configuration path for the registered operation.
        root: Repository root containing the registered artifacts.

    Returns:
        Expected bar opening timestamps through the cutoff.
    """
    calendar = _load_calendar(pin, symbol=symbol, root=root or repository_root(__file__))
    first, cutoff = _utc(first), _utc(cutoff)
    start, end = _utc(calendar["coverage_start"]), _utc(calendar["coverage_end"])
    if not start <= first < cutoff <= end:
        raise ValueError("live source calendar coverage is insufficient")
    if timeframe not in _TIMEFRAME_DURATION:
        raise ValueError("unsupported live calendar timeframe")
    duration = _TIMEFRAME_DURATION[timeframe]
    from market_data.transforms.session_schedule import scheduled_session_close_map

    scheduled = scheduled_session_close_map(config)
    pieces: list[pd.DatetimeIndex] = []
    slot_count = 0
    previous_end = start
    for segment in calendar["segments"]:
        opened, closed = _utc(segment["open"]), _utc(segment["close"])
        if not start <= opened < closed <= end or opened < previous_end:
            raise ValueError("live source calendar segments overlap or exceed coverage")
        previous_end = closed
        if closed <= first or opened >= cutoff:
            continue
        if timeframe not in segment["anchors"]:
            raise ValueError("live source calendar has no timeframe grid")
        anchor = _utc(segment["anchors"][timeframe])
        lower = max(first, opened)
        # Ceiling division also works for anchors later than the segment.
        steps = -((anchor.value - lower.value) // duration.value)
        grid_start = anchor + steps * duration
        if grid_start >= min(closed, cutoff):
            continue
        upper = min(closed, cutoff)
        slot_count += (upper.value - grid_start.value + duration.value - 1) // duration.value
        if slot_count > 2_000_000:
            raise ValueError("live source calendar exceeds supported history")
        slots = pd.date_range(grid_start, upper, freq=duration, inclusive="left")
        complete = slots + duration <= closed
        # A shortened final bar is valid only if the research clock closes it
        # at the segment boundary. The regular clock also controls availability.
        if not complete.all():
            edge = pd.DataFrame(index=slots[~complete].tz_convert(str(config.data.tz)))
            edge_close = pd.DatetimeIndex(
                timeframe_close_times(
                    edge, timeframe, scheduled, str(config.session.get("start", "16:30"))
                )
            ).tz_convert("UTC")
            complete = complete.copy()
            complete[~complete] = edge_close == closed
        slots = slots[complete]
        if len(slots):
            local = pd.DataFrame(index=slots.tz_convert(str(config.data.tz)))
            available = pd.DatetimeIndex(
                timeframe_close_times(
                    local, timeframe, scheduled, str(config.session.get("start", "16:30"))
                )
            ).tz_convert("UTC")
            pieces.append(slots[available <= cutoff])
    if not pieces:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.DatetimeIndex(pieces[0].append(pieces[1:]))
