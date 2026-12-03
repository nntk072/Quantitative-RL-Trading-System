"""Native event conversion guards, tape cursor length and engine feeding in execution_sources."""

from __future__ import annotations

from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import QUOTE_SCHEMA
from market_data.execution_sources import (
    NativeBar,
    NativeEvent,
    NativeQuote,
    _check_strictly_increasing,
    _TapeSource,
    feed_source_into_engine,
    quotes_to_native,
)

TICK = 0.5


def _quote_table(*, sequence: int, bid: float | None, ask: float | None) -> pa.Table:
    columns: dict[str, list[Any]] = {
        "event_time": [1_700_000_000_000_000_000],
        "available_at": [1_700_000_000_000_000_000],
        "source_sequence": [sequence],
        "instrument_id": ["US100.cash"],
        "source_id": ["test-source"],
        "schema_id": ["market-event.v1"],
        "bid": [bid],
        "ask": [ask],
        "bid_size": [None],
        "ask_size": [None],
        "source_flags": [0],
    }
    arrays = []
    for field in QUOTE_SCHEMA:
        values = columns[field.name]
        if pa.types.is_timestamp(field.type):
            arrays.append(pa.array(values, type=pa.int64()).cast(field.type))
        else:
            arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=QUOTE_SCHEMA)


class _RecordingEngine:
    """Stand-in for the native ExecutionEngine that records every fed event."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def process_bar(self, *args: Any) -> None:
        self.calls.append(("bar", args))

    def process_quote(self, *args: Any) -> None:
        self.calls.append(("quote", args))


def test_quotes_to_native_refuses_negative_source_sequence() -> None:
    table = _quote_table(sequence=-1, bid=100.0, ask=100.5)

    with pytest.raises(ValueError, match="non-negative 64-bit"):
        quotes_to_native(table, tick_size=TICK)


def test_quotes_to_native_refuses_bid_above_ask_via_validator() -> None:
    table = _quote_table(sequence=1, bid=100.5, ask=100.0)

    with pytest.raises(ValueError, match="quote table has 1 problem"):
        quotes_to_native(table, tick_size=TICK)


def test_quotes_to_native_converts_a_valid_quote_to_integer_ticks() -> None:
    table = _quote_table(sequence=7, bid=100.0, ask=100.5)

    quotes = quotes_to_native(table, tick_size=TICK)

    assert quotes == [
        NativeQuote(time_ns=1_700_000_000_000_000_000, seq=7, bid=200, ask=201),
    ]


def test_strictly_increasing_check_refuses_repeated_key() -> None:
    events: list[NativeEvent] = [
        NativeQuote(time_ns=10, seq=1, bid=1, ask=2),
        NativeQuote(time_ns=10, seq=1, bid=1, ask=2),
    ]

    with pytest.raises(ValueError, match="not strictly increasing"):
        _check_strictly_increasing(events)


def test_strictly_increasing_check_refuses_out_of_order_keys() -> None:
    events: list[NativeEvent] = [
        NativeBar(time_ns=20, seq=0, close_time_ns=30, open=1, high=2, low=1, close=2),
        NativeBar(time_ns=10, seq=0, close_time_ns=30, open=1, high=2, low=1, close=2),
    ]

    with pytest.raises(ValueError, match="not strictly increasing"):
        _check_strictly_increasing(events)


def test_tape_source_reports_total_length_before_and_after_consumption() -> None:
    bar = NativeBar(time_ns=1, seq=0, close_time_ns=2, open=1, high=2, low=1, close=2)
    quote = NativeQuote(time_ns=2, seq=1, bid=1, ask=2)
    source = _TapeSource([bar, quote])

    assert len(source) == 2
    assert source.next_event() == bar
    assert len(source) == 2
    assert source.next_event() == quote
    assert source.next_event() is None
    assert len(source) == 2


def test_feed_source_into_engine_routes_bars_and_quotes_in_order() -> None:
    bar = NativeBar(time_ns=60, seq=0, close_time_ns=120, open=10, high=12, low=9, close=11)
    quote = NativeQuote(time_ns=130, seq=1, bid=11, ask=12)
    source = _TapeSource([bar, quote])
    engine = _RecordingEngine()

    fed = feed_source_into_engine(engine, source)

    assert fed == 2
    assert engine.calls == [
        ("bar", (60, 0, 120, 10, 12, 9, 11, None)),
        ("quote", (130, 1, 11, 12)),
    ]
    assert source.next_event() is None


def test_feed_source_into_engine_empty_source_feeds_nothing() -> None:
    engine = _RecordingEngine()

    assert feed_source_into_engine(engine, _TapeSource([])) == 0
    assert engine.calls == []
