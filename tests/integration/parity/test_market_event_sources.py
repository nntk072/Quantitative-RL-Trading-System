"""MarketEventSource adapters for Arrow/Parquet and MT5 CSV (NATIVE-EXECUTION item 4).

Inputs are small local fixtures: a tab-separated MT5 export committed next to this file, and
Parquet files written into ``tmp_path`` from the same rows. The committed adapter output
``tests/fixtures/parity/native/execution/market_source_adapter_v1.json`` is what the Rust crate replays.
Regenerate it with ``QRL_REGENERATE_NATIVE_EXECUTION_ADAPTER_FIXTURE=1``.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import BAR_SCHEMA, QUOTE_SCHEMA, mt5_export_to_bars
from market_data.event_schemas import NORMALIZED_EVENT_SCHEMA
from market_data.execution_sources import (
    ArrowParquetEventSource,
    Mt5CsvBarSource,
    NativeBar,
    NativeQuote,
    bars_to_native,
    quotes_to_native,
    read_mt5_export,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURES = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity" / "native" / "execution"
)
MT5_FIXTURE = FIXTURES / "mt5_export_small.tsv"
ADAPTER_FIXTURE = (
    REPO
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "execution"
    / "market_source_adapter_v1.json"
)
TICK = 0.01
INSTRUMENT = "US100.cash"

# Helsinki 2024-12-30 01:05 is EET (UTC+2): 2024-12-29 23:05 UTC.
FIRST_OPEN_NS = int(datetime(2024, 12, 29, 23, 5, tzinfo=UTC).timestamp()) * 1_000_000_000


def _mt5_source() -> Mt5CsvBarSource:
    return Mt5CsvBarSource(MT5_FIXTURE, instrument_id=INSTRUMENT, timeframe="M1", tick_size=TICK)


def _drain(source: Any) -> list[Any]:
    events: list[Any] = []
    while (event := source.next_event()) is not None:
        events.append(event)
    return events


def _document(bars: list[NativeBar]) -> dict[str, Any]:
    return {
        "schema_version": "native_market_source_adapter.v1",
        "semantics_version": "native-execution.v1",
        "source": "mt5_csv",
        "generator": "tests/integration/parity/test_market_event_sources.py",
        "tick_size": TICK,
        "bars": [
            {
                "time_ns": bar.time_ns,
                "seq": bar.seq,
                "close_time_ns": bar.close_time_ns,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
            }
            for bar in bars
        ],
    }


def test_mt5_source_quarantines_dst_rows_and_converts_the_rest() -> None:
    source = _mt5_source()
    assert [(p.row, p.reason) for p in source.problems] == [
        (3, "nonexistent local time (DST spring-forward)"),
        (4, "ambiguous local time (DST fall-back)"),
    ]
    bars = _drain(source)
    assert len(bars) == 4
    assert all(isinstance(bar, NativeBar) for bar in bars)


def test_mt5_source_emits_utc_times_and_integer_ticks_in_engine_order() -> None:
    bars = _drain(_mt5_source())
    assert bars[0].time_ns == FIRST_OPEN_NS
    assert bars[0].close_time_ns == FIRST_OPEN_NS + 60 * 1_000_000_000
    keys = [(bar.time_ns, bar.seq) for bar in bars]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    # 21515.15 at tick 0.01 is 2151515 ticks; the source keeps every price exact.
    assert (bars[0].open, bars[0].high, bars[0].low, bars[0].close) == (
        2151515,
        2151515,
        2150185,
        2150265,
    )
    # Source sequence is the file row index, so the 01:08 row keeps its position 5.
    assert bars[-1].seq == 5


def test_mt5_source_exhausted_returns_none_repeatedly() -> None:
    source = _mt5_source()
    _drain(source)
    assert source.next_event() is None
    assert source.next_event() is None


def test_mt5_source_matches_committed_adapter_output() -> None:
    bars = _drain(_mt5_source())
    document = _document(bars)
    if os.environ.get("QRL_REGENERATE_NATIVE_EXECUTION_ADAPTER_FIXTURE") == "1":
        ADAPTER_FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(ADAPTER_FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_parquet_bar_source_reconciles_with_the_mt5_csv_source(tmp_path: Path) -> None:
    table, _ = mt5_export_to_bars(
        read_mt5_export(MT5_FIXTURE), instrument_id=INSTRUMENT, timeframe="M1"
    )
    path = tmp_path / "bars.parquet"
    pq.write_table(table, path)
    parquet_bars = _drain(ArrowParquetEventSource(path, tick_size=TICK))
    assert parquet_bars == _drain(_mt5_source())


def _quote_table(bid: list[float | None], ask: list[float | None]) -> pa.Table:
    rows = len(bid)
    ns = [FIRST_OPEN_NS + i * 1_000_000_000 for i in range(rows)]
    return pa.table(
        {
            "event_time": pa.array(ns, type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array(ns, type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array(list(range(rows)), type=pa.int64()),
            "instrument_id": pa.array([INSTRUMENT] * rows, type=pa.string()),
            "source_id": pa.array(["test"] * rows, type=pa.string()),
            "schema_id": pa.array(["market-event.v1"] * rows, type=pa.string()),
            "bid": pa.array(bid, type=pa.float64()),
            "ask": pa.array(ask, type=pa.float64()),
            "bid_size": pa.nulls(rows, type=pa.float64()),
            "ask_size": pa.nulls(rows, type=pa.float64()),
            "source_flags": pa.array([0] * rows, type=pa.int32()),
        },
        schema=QUOTE_SCHEMA,
    )


def test_parquet_quote_source_yields_integer_tick_quotes(tmp_path: Path) -> None:
    path = tmp_path / "quotes.parquet"
    pq.write_table(_quote_table([21500.00, 21500.10], [21500.02, 21500.12]), path)
    quotes = _drain(ArrowParquetEventSource(path, tick_size=TICK))
    assert quotes == [
        NativeQuote(time_ns=FIRST_OPEN_NS, seq=0, bid=2150000, ask=2150002),
        NativeQuote(time_ns=FIRST_OPEN_NS + 1_000_000_000, seq=1, bid=2150010, ask=2150012),
    ]


def test_one_sided_quote_is_refused() -> None:
    with pytest.raises(ValueError, match="one-sided"):
        quotes_to_native(_quote_table([21500.0], [None]), tick_size=TICK)


def test_non_tick_price_is_refused_and_names_the_row() -> None:
    with pytest.raises(ValueError, match="row 1"):
        quotes_to_native(_quote_table([21500.0, 21500.005], [21500.5, 21500.5]), tick_size=TICK)


def test_invalid_tick_size_is_refused() -> None:
    table = _quote_table([21500.0], [21500.1])
    for bad in (0.0, -0.01, float("nan")):
        with pytest.raises(ValueError, match="tick_size"):
            quotes_to_native(table, tick_size=bad)


def test_layout_mismatch_is_refused(tmp_path: Path) -> None:
    empty = pa.Table.from_pylist([], schema=NORMALIZED_EVENT_SCHEMA)
    path = tmp_path / "normalized.parquet"
    pq.write_table(empty, path)
    with pytest.raises(ValueError, match="neither the bar layout nor the quote layout"):
        ArrowParquetEventSource(path, tick_size=TICK)


def test_bar_table_with_invalid_ohlc_is_refused() -> None:
    table = _bar_table(open_=[100.0], high=[99.0], low=[98.0], close=[99.5])
    with pytest.raises(ValueError, match="problem"):
        bars_to_native(table, tick_size=TICK)


def test_two_instruments_in_one_source_are_refused() -> None:
    table = _bar_table(
        open_=[100.0, 100.0], high=[101.0, 101.0], low=[99.0, 99.0], close=[100.5, 100.5]
    )
    columns = {name: table.column(name) for name in table.column_names}
    columns["instrument_id"] = pa.array(["US100.cash", "US500.cash"], type=pa.string())
    mixed = pa.table(columns, schema=BAR_SCHEMA)
    with pytest.raises(ValueError, match="exactly one instrument"):
        bars_to_native(mixed, tick_size=TICK)


def test_bar_table_converts_once_per_row_with_the_exact_schema() -> None:
    table = _bar_table(open_=[100.0], high=[101.0], low=[99.0], close=[100.5])
    assert table.schema.equals(BAR_SCHEMA)
    assert len(bars_to_native(table, tick_size=TICK)) == 1


def _bar_table(
    *, open_: list[float], high: list[float], low: list[float], close: list[float]
) -> pa.Table:
    rows = len(open_)
    ns = [FIRST_OPEN_NS + i * 60_000_000_000 for i in range(rows)]
    close_ns = [t + 60_000_000_000 for t in ns]
    table = pa.table(
        {
            "event_time": pa.array(ns, type=pa.timestamp("ns", tz="UTC")),
            "close_time": pa.array(close_ns, type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array(close_ns, type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array(list(range(rows)), type=pa.int64()),
            "instrument_id": pa.array([INSTRUMENT] * rows, type=pa.string()),
            "source_id": pa.array(["test"] * rows, type=pa.string()),
            "schema_id": pa.array(["market-event.v1"] * rows, type=pa.string()),
            "open": pa.array(open_, type=pa.float64()),
            "high": pa.array(high, type=pa.float64()),
            "low": pa.array(low, type=pa.float64()),
            "close": pa.array(close, type=pa.float64()),
            "volume": pa.array([1.0] * rows, type=pa.float64()),
        },
        schema=BAR_SCHEMA,
    )
    return table
