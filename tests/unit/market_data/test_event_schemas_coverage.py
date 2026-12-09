"""Normalized-event size rule, feature-row content rules and the event-type guard in market_data.event_schemas."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import FEATURE_ROW_SCHEMA_ID
from market_data.event_schemas import (
    FEATURE_ROW_SCHEMA,
    normalized_events_from_arrays,
    validate_feature_rows,
    validate_normalized_events,
)

EVENT = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)


def _feature_table(*, schema_id: str, content_hash: str) -> pa.Table:
    row: dict[str, object] = {
        "event_time": EVENT,
        "available_at": EVENT,
        "instrument_id": "US100",
        "feature_set_id": "unit-set",
        "feature_version": "v1",
        "content_hash": content_hash,
        "schema_id": schema_id,
        "session_eligible": True,
        "values": [1.5],
    }
    return pa.Table.from_pylist([row], schema=FEATURE_ROW_SCHEMA)


def test_negative_trade_size_is_flagged_as_a_normalized_event_problem() -> None:
    table = normalized_events_from_arrays(
        event_time=np.array(["2026-01-02T09:30:00"], dtype="datetime64[ns]"),
        available_at=np.array(["2026-01-02T09:30:00"], dtype="datetime64[ns]"),
        source_sequence=np.array([1], dtype=np.int64),
        instrument_id="US100",
        source_id="unit-source",
        event_type="trade",
        values={"value_a": np.array([100.0]), "size": np.array([-1.0])},
    )

    problems = validate_normalized_events(table)

    assert [(p.row, p.reason) for p in problems] == [(0, "size must be finite and non-negative")]


def test_unknown_event_type_is_refused_when_building_a_table() -> None:
    with pytest.raises(ValueError, match="unknown event_type 'depth'"):
        normalized_events_from_arrays(
            event_time=np.array(["2026-01-02T09:30:00"], dtype="datetime64[ns]"),
            available_at=np.array(["2026-01-02T09:30:00"], dtype="datetime64[ns]"),
            source_sequence=np.array([1], dtype=np.int64),
            instrument_id="US100",
            source_id="unit-source",
            event_type="depth",
            values={},
        )


def test_feature_row_with_wrong_schema_id_is_flagged() -> None:
    table = _feature_table(schema_id="not-the-feature-schema", content_hash="abc")

    problems = validate_feature_rows(table, ["unit_feature"])

    assert [(p.row, p.reason) for p in problems] == [
        (0, f"schema_id must be {FEATURE_ROW_SCHEMA_ID!r}")
    ]


def test_feature_row_without_content_hash_is_flagged() -> None:
    table = _feature_table(schema_id=FEATURE_ROW_SCHEMA_ID, content_hash="")

    problems = validate_feature_rows(table, ["unit_feature"])

    assert [(p.row, p.reason) for p in problems] == [(0, "content_hash is required")]


def test_well_formed_feature_row_has_no_problems() -> None:
    table = _feature_table(schema_id=FEATURE_ROW_SCHEMA_ID, content_hash="abc")

    assert validate_feature_rows(table, ["unit_feature"]) == []
