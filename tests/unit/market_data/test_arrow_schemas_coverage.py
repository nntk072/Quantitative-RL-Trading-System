"""Validator and schema-id rules in market_data.arrow_schemas."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import (
    BAR_SCHEMA,
    CALENDAR_SCHEMA,
    NORMALIZED_EVENT_SCHEMA_ID,
    SCHEMA_VERSION,
    TRADE_SCHEMA,
    require_schema_id,
    validate_bars,
    validate_calendar,
    validate_trades,
)

EVENT = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 1, 2, 9, 31, tzinfo=UTC)
EARLIER = EVENT - timedelta(minutes=1)
MUCH_LATER = EVENT + timedelta(hours=2)


def _bar(*, close_time: datetime, open_price: float) -> dict[str, object]:
    return {
        "event_time": EVENT,
        "close_time": close_time,
        "available_at": close_time,
        "source_sequence": 1,
        "instrument_id": "US100",
        "source_id": "mt5",
        "schema_id": SCHEMA_VERSION,
        "open": open_price,
        "high": 101.0,
        "low": 99.5,
        "close": 100.5,
        "volume": None,
    }


def _table(row: dict[str, object]) -> pa.Table:
    return pa.Table.from_pylist([row], schema=BAR_SCHEMA)


def _trade(
    *,
    available_at: datetime = EVENT,
    source_sequence: int = 1,
    price: float = 100.0,
    size: float | None = 1.0,
) -> dict[str, object]:
    return {
        "event_time": EVENT,
        "available_at": available_at,
        "source_sequence": source_sequence,
        "instrument_id": "US100",
        "source_id": "mt5",
        "schema_id": SCHEMA_VERSION,
        "price": price,
        "size": size,
        "source_flags": 0,
    }


def _calendar_row(
    *,
    session_open: datetime = EVENT,
    session_close: datetime = LATER,
    session_kind: str = "trading",
    instrument_id: str = "US100",
) -> dict[str, object]:
    return {
        "instrument_id": instrument_id,
        "session_open": session_open,
        "session_close": session_close,
        "session_kind": session_kind,
        "source_id": "mt5",
        "schema_id": SCHEMA_VERSION,
    }


def test_bar_whose_close_is_not_after_its_event_time_is_flagged() -> None:
    table = _table(_bar(close_time=EVENT, open_price=100.0))

    problems = validate_bars(table)

    assert [(p.row, p.reason) for p in problems] == [(0, "close_time must follow event_time")]


def test_bar_with_non_positive_open_is_flagged_once_and_skips_bounds_check() -> None:
    table = _table(_bar(close_time=LATER, open_price=0.0))

    problems = validate_bars(table)

    assert [(p.row, p.reason) for p in problems] == [(0, "OHLC must be finite and positive")]


def test_well_formed_bar_has_no_problems() -> None:
    assert validate_bars(_table(_bar(close_time=LATER, open_price=100.0))) == []


def test_validate_trades_accepts_valid_rows_including_null_size() -> None:
    table = pa.Table.from_pylist(
        [_trade(source_sequence=1, size=2.5), _trade(source_sequence=2, size=None)],
        schema=TRADE_SCHEMA,
    )

    assert validate_trades(table) == []


def test_validate_trades_flags_causality_duplicates_price_and_size_violations() -> None:
    table = pa.Table.from_pylist(
        [
            _trade(available_at=EARLIER, source_sequence=7, price=0.0, size=-1.0),
            _trade(available_at=EVENT, source_sequence=7, price=100.0, size=1.0),
        ],
        schema=TRADE_SCHEMA,
    )

    problems = [(p.row, p.reason) for p in validate_trades(table)]

    assert (0, "available_at precedes event_time") in problems
    assert (0, "duplicate (instrument, source_sequence)") in problems
    assert (1, "duplicate (instrument, source_sequence)") in problems
    assert (0, "price must be finite and positive") in problems
    assert (0, "size must be finite and non-negative") in problems


def test_validate_calendar_accepts_disjoint_sessions() -> None:
    table = pa.Table.from_pylist(
        [
            _calendar_row(session_open=EVENT, session_close=LATER, session_kind="trading"),
            _calendar_row(session_open=LATER, session_close=MUCH_LATER, session_kind="early_close"),
        ],
        schema=CALENDAR_SCHEMA,
    )

    assert validate_calendar(table) == []


def test_validate_calendar_flags_bad_bounds_unknown_kind_and_overlaps() -> None:
    mid = EVENT + timedelta(seconds=30)
    table = pa.Table.from_pylist(
        [
            _calendar_row(session_open=EVENT, session_close=LATER, session_kind="trading"),
            _calendar_row(session_open=mid, session_close=MUCH_LATER, session_kind="holiday"),
            _calendar_row(
                session_open=LATER,
                session_close=LATER,
                session_kind="closed",
                instrument_id="US500",
            ),
        ],
        schema=CALENDAR_SCHEMA,
    )

    problems = [(p.row, p.reason) for p in validate_calendar(table)]

    assert (0, "session overlaps the next session") in problems
    assert (1, "session overlaps the previous session") in problems
    assert (1, "unknown session_kind 'holiday'") in problems
    assert (2, "session_close must follow session_open") in problems


def test_require_schema_id_returns_single_supported_id_and_rejects_invalid_tables() -> None:
    valid = _table(_bar(close_time=LATER, open_price=100.0))
    assert require_schema_id(valid) == SCHEMA_VERSION

    empty = pa.Table.from_pylist([], schema=BAR_SCHEMA)
    with pytest.raises(ValueError, match="exactly one schema_id"):
        require_schema_id(empty)

    unknown_row = _bar(close_time=LATER, open_price=100.0)
    unknown_row["schema_id"] = "unknown.v9"
    with pytest.raises(ValueError, match="unsupported schema_id"):
        require_schema_id(_table(unknown_row))

    with pytest.raises(ValueError, match="unsupported schema_id"):
        require_schema_id(valid, accepted=frozenset({NORMALIZED_EVENT_SCHEMA_ID}))
