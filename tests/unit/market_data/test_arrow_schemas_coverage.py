"""Bar validator rules for close ordering and positive OHLC in market_data.arrow_schemas."""

from __future__ import annotations

from datetime import UTC, datetime

import pyarrow as pa  # type: ignore[import-untyped]

from market_data.arrow_schemas import BAR_SCHEMA, SCHEMA_VERSION, validate_bars

EVENT = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 1, 2, 9, 31, tzinfo=UTC)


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
