"""Depth-event validation rejects inconsistent clocks and book fields."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa
import pytest

from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    DEPTH_EVENT_SCHEMA_ID,
    validate_depth_events,
)


def _row() -> dict[str, Any]:
    timestamp = datetime(2026, 1, 5, tzinfo=UTC)
    return {
        "event_time": timestamp,
        "received_at": timestamp,
        "available_at": timestamp,
        "source_sequence": 1,
        "event_index": 0,
        "instrument_id": "CME.ESZ6",
        "venue": "CME",
        "source_id": "feed",
        "channel_id": "mbp-10",
        "schema_id": DEPTH_EVENT_SCHEMA_ID,
        "record_type": "snapshot",
        "side": "bid",
        "level": 0,
        "order_id": None,
        "action": "snapshot",
        "price_ticks": 100,
        "quantity": 1,
        "source_flags": 0,
    }


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"source_sequence": -1}, "source_sequence must be non-negative"),
        ({"event_index": -1}, "event_index must be non-negative"),
        ({"source_id": ""}, "source_id must be non-empty"),
        ({"channel_id": ""}, "channel_id must be null"),
        ({"source_flags": -1}, "source_flags must be non-negative"),
        ({"side": None}, "book level side"),
        ({"level": None}, "missing depth level"),
        ({"price_ticks": None}, "requires price_ticks"),
        ({"quantity": 0}, "quantity must be positive"),
        ({"action": "add"}, "snapshot record_type requires snapshot action"),
    ],
)
def test_depth_event_rejects_invalid_fields(changes: dict[str, Any], reason: str) -> None:
    table = pa.Table.from_pylist([{**_row(), **changes}], schema=DEPTH_EVENT_SCHEMA)
    assert any(reason in problem.reason for problem in validate_depth_events(table))


def test_depth_event_checks_availability_and_duplicate_keys() -> None:
    row = _row()
    row["available_at"] -= timedelta(seconds=1)
    table = pa.Table.from_pylist([row, row], schema=DEPTH_EVENT_SCHEMA)
    reasons = [problem.reason for problem in validate_depth_events(table)]
    assert "available_at precedes received_at" in reasons
    assert "available_at precedes event_time" in reasons
    assert any("duplicate" in reason for reason in reasons)


def test_reset_cannot_carry_book_levels() -> None:
    row = {**_row(), "record_type": "reset", "action": "reset"}
    table = pa.Table.from_pylist([row], schema=DEPTH_EVENT_SCHEMA)
    assert any(
        "must not carry a book level" in problem.reason for problem in validate_depth_events(table)
    )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"schema_id": "unregistered"}, "schema_id is unsupported"),
        ({"record_type": "unknown"}, "unknown record_type"),
        ({"action": "unknown"}, "unknown action"),
        ({"record_type": "delta"}, "delta record_type requires a delta action"),
        ({"record_type": "delta", "action": "reset"}, "reset action requires reset record_type"),
        ({"record_type": "reset", "action": "add"}, "reset record_type requires reset action"),
        ({"order_id": ""}, "order_id must be non-empty"),
        ({"level": -1}, "book level must be a non-negative integer"),
        ({"quantity": -1}, "quantity must be positive"),
    ],
)
def test_depth_event_rejects_inconsistent_record_semantics(
    changes: dict[str, Any], reason: str
) -> None:
    table = pa.Table.from_pylist([{**_row(), **changes}], schema=DEPTH_EVENT_SCHEMA)
    assert any(reason in problem.reason for problem in validate_depth_events(table))
