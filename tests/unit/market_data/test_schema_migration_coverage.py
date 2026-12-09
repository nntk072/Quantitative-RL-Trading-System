"""Correction validation and latest-revision selection in market_data.schema_migration."""

from __future__ import annotations

from datetime import UTC, datetime

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import BAR_REVISED_SCHEMA, BAR_REVISED_SCHEMA_ID
from market_data.schema_migration import append_correction, latest_revision

T0 = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
T1 = datetime(2026, 1, 2, 9, 31, tzinfo=UTC)


def _v2_row(event: datetime, revision: int, *, close: float = 100.5) -> dict[str, object]:
    return {
        "event_time": event,
        "close_time": datetime(
            event.year, event.month, event.day, event.hour, event.minute + 1, tzinfo=UTC
        ),
        "available_at": datetime(
            event.year, event.month, event.day, event.hour, event.minute + 1, tzinfo=UTC
        ),
        "source_sequence": 1,
        "instrument_id": "US100",
        "source_id": "mt5",
        "schema_id": BAR_REVISED_SCHEMA_ID,
        "open": 100.0,
        "high": 101.0,
        "low": 99.5,
        "close": close,
        "volume": None,
        "revision": revision,
    }


def _v2_table(rows: list[dict[str, object]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=BAR_REVISED_SCHEMA)


def test_correction_with_close_not_after_event_is_refused_and_names_the_row() -> None:
    history = _v2_table([_v2_row(T0, 0)])
    bad = _v2_row(T1, 0)
    bad["close_time"] = T1
    bad["available_at"] = T1
    correction = _v2_table([bad])

    with pytest.raises(
        ValueError, match="correction produced invalid bars: close_time must follow"
    ):
        append_correction(history, correction)


def test_correction_appends_next_revision_and_keeps_history() -> None:
    history = _v2_table([_v2_row(T0, 0, close=100.0)])
    correction = _v2_table([_v2_row(T0, 0, close=101.0)])

    merged = append_correction(history, correction)

    assert merged.column("revision").to_pylist() == [0, 1]
    assert merged.column("close").to_pylist() == [100.0, 101.0]


def test_latest_revision_keeps_highest_revision_per_bar_in_first_seen_order() -> None:
    table = _v2_table(
        [
            _v2_row(T0, 0, close=100.0),
            _v2_row(T0, 1, close=101.0),
            _v2_row(T1, 0, close=102.0),
        ]
    )

    current = latest_revision(table)

    assert current.column("revision").to_pylist() == [1, 0]
    assert current.column("close").to_pylist() == [101.0, 102.0]
