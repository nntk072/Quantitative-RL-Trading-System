"""Normalized event and feature-row schemas: validators, nulls, causality and Parquet round trip (DATA-SCHEMAS)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from market_data.arrow_schemas import (
    DEPTH_EVENT_SCHEMA_ID,
    FEATURE_ROW_SCHEMA_ID,
    FUTURES_TRADE_SCHEMA_ID,
    NORMALIZED_EVENT_SCHEMA_ID,
    require_schema_id,
)
from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    FEATURE_ROW_SCHEMA,
    FUTURES_TRADE_SCHEMA,
    NORMALIZED_EVENT_SCHEMA,
    normalized_events_from_arrays,
    validate_depth_events,
    validate_feature_rows,
    validate_futures_trades,
    validate_normalized_events,
)

T0 = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
T1 = datetime(2026, 1, 2, 9, 31, tzinfo=UTC)
T2 = datetime(2026, 1, 2, 9, 32, tzinfo=UTC)
T0_NS = np.datetime64("2026-01-02T09:30:00", "ns")
T1_NS = np.datetime64("2026-01-02T09:31:00", "ns")


def _events(kind: str, **values: np.ndarray) -> pa.Table:  # type: ignore[type-arg]
    return normalized_events_from_arrays(
        event_time=np.array([T0_NS, T1_NS]),
        available_at=np.array([T0_NS, T1_NS]),
        source_sequence=np.array([1, 2]),
        instrument_id="US100.cash",
        source_id="mt5",
        event_type=kind,
        values=dict(values),
    )


def _quote_table() -> pa.Table:
    return _events("quote", value_a=np.array([100.0, 100.1]), value_b=np.array([100.2, 100.3]))


def _bar_table() -> pa.Table:
    return _events(
        "bar",
        value_a=np.array([100.0, 100.0]),
        value_b=np.array([101.0, 101.0]),
        value_c=np.array([99.0, 99.0]),
        value_d=np.array([100.5, 100.5]),
        size=np.array([10.0, 12.0]),
    )


def _replace_column(table: pa.Table, name: str, values: pa.Array) -> pa.Table:
    """Replace one column and keep its declared field, so the table keeps the canonical layout."""
    return table.set_column(table.schema.get_field_index(name), table.schema.field(name), values)


def _futures_trades() -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([T0], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([T0], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array([T1], type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array([7], type=pa.int64()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["databento"],
            "channel_id": ["GLBX.MDP3:7"],
            "schema_id": [FUTURES_TRADE_SCHEMA_ID],
            "price_ticks": pa.array([-1], type=pa.int64()),
            "quantity": pa.array([2], type=pa.int64()),
            "source_flags": pa.array([0], type=pa.int32()),
        },
        schema=FUTURES_TRADE_SCHEMA,
    )


def _depth_events() -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([T0, T1], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([T0, T1], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array([T0, T1], type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array([8, 9], type=pa.int64()),
            "event_index": pa.array([0, 0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6", "CME.ESZ6"],
            "venue": ["CME", "CME"],
            "source_id": ["databento", "databento"],
            "channel_id": ["GLBX.MDP3:7", "GLBX.MDP3:7"],
            "schema_id": [DEPTH_EVENT_SCHEMA_ID, DEPTH_EVENT_SCHEMA_ID],
            "record_type": ["snapshot", "delta"],
            "side": ["bid", "ask"],
            "level": pa.array([0, 1], type=pa.int32()),
            "order_id": [None, "actual-provider-order-id"],
            "action": ["snapshot", "add"],
            "price_ticks": pa.array([-1, 0], type=pa.int64()),
            "quantity": pa.array([2, 1], type=pa.int64()),
            "source_flags": pa.array([0, 0], type=pa.int32()),
        },
        schema=DEPTH_EVENT_SCHEMA,
    )


def test_builders_produce_the_declared_schema_and_null_non_applicable_fields() -> None:
    quotes = _quote_table()
    assert quotes.schema.equals(NORMALIZED_EVENT_SCHEMA)
    assert quotes.column("value_c").null_count == 2
    assert quotes.column("size").null_count == 2
    assert set(quotes.column("schema_id").to_pylist()) == {NORMALIZED_EVENT_SCHEMA_ID}
    assert require_schema_id(quotes) == NORMALIZED_EVENT_SCHEMA_ID


def test_valid_quotes_trades_and_bars_have_no_problems() -> None:
    assert validate_normalized_events(_quote_table()) == []
    assert validate_normalized_events(_bar_table()) == []
    trades = normalized_events_from_arrays(
        event_time=np.array([T0_NS]),
        available_at=np.array([T0_NS]),
        source_sequence=np.array([1]),
        instrument_id="US100.cash",
        source_id="mt5",
        event_type="trade",
        values={"value_a": np.array([100.1]), "size": np.array([3.0])},
    )
    assert validate_normalized_events(trades) == []


def test_futures_trade_schema_preserves_signed_ticks_and_causal_availability() -> None:
    table = _futures_trades()

    assert validate_futures_trades(table) == []
    assert table.schema.equals(FUTURES_TRADE_SCHEMA)
    assert table.column("price_ticks").to_pylist() == [-1]


def test_futures_trades_reject_bad_availability_duplicate_sequence_and_zero_quantity() -> None:
    table = pa.concat_tables([_futures_trades(), _futures_trades()])
    table = _replace_column(
        table, "available_at", pa.array([T1, T0], type=pa.timestamp("ns", tz="UTC"))
    )
    table = _replace_column(
        table, "received_at", pa.array([T0, T1], type=pa.timestamp("ns", tz="UTC"))
    )
    table = _replace_column(table, "quantity", pa.array([2, 0], type=pa.int64()))

    assert [(problem.row, problem.reason) for problem in validate_futures_trades(table)] == [
        (1, "duplicate (source_id, channel_id, source_sequence, event_index)"),
        (1, "available_at precedes received_at"),
        (1, "quantity must be positive"),
    ]


def test_futures_trade_availability_cannot_precede_exchange_event_time() -> None:
    table = _replace_column(
        _futures_trades(),
        "event_time",
        pa.array([T2], type=pa.timestamp("ns", tz="UTC")),
    )

    assert [problem.reason for problem in validate_futures_trades(table)] == [
        "available_at precedes event_time"
    ]


def test_futures_trade_identity_includes_event_index_not_only_source_sequence() -> None:
    table = pa.concat_tables([_futures_trades(), _futures_trades()])
    table = _replace_column(table, "event_index", pa.array([0, 1], type=pa.int64()))

    assert validate_futures_trades(table) == []


def test_depth_events_allow_absent_mbp_order_ids_and_actual_mbo_ids() -> None:
    table = _depth_events()

    assert validate_depth_events(table) == []
    assert table.column("order_id").to_pylist() == [None, "actual-provider-order-id"]


def test_mbo_cancel_and_fill_keep_order_identity_without_fabricated_level() -> None:
    table = _depth_events().slice(1, 1)
    table = _replace_column(table, "level", pa.array([None], type=pa.int32()))
    table = _replace_column(table, "action", pa.array(["cancel"]))
    table = _replace_column(table, "quantity", pa.array([1], type=pa.int64()))

    assert validate_depth_events(table) == []
    assert table.column("order_id").to_pylist() == ["actual-provider-order-id"]


def test_depth_reset_must_not_fabricate_a_book_level() -> None:
    table = _depth_events().slice(0, 1)
    for name, value in (("record_type", "reset"), ("action", "reset")):
        table = _replace_column(table, name, pa.array([value]))
    table = _replace_column(table, "price_ticks", pa.array([None], type=pa.int64()))
    table = _replace_column(table, "quantity", pa.array([None], type=pa.int64()))
    table = _replace_column(table, "side", pa.array([None], type=pa.string()))
    table = _replace_column(table, "level", pa.array([None], type=pa.int32()))
    table = _replace_column(table, "order_id", pa.array([None], type=pa.string()))

    assert validate_depth_events(table) == []


def test_depth_record_type_and_action_must_agree() -> None:
    table = _replace_column(_depth_events(), "action", pa.array(["add", "add"]))

    assert [problem.reason for problem in validate_depth_events(table)] == [
        "snapshot record_type requires snapshot action"
    ]


def test_unknown_event_type_is_flagged_and_not_checked_further() -> None:
    table = _events("quote", value_a=np.array([100.0, 100.1]), value_b=np.array([100.2, 100.3]))
    bad = _replace_column(table, "event_type", pa.array(["tick", "quote"]))
    assert [(p.row, p.reason) for p in validate_normalized_events(bad)] == [
        (0, "unknown event_type 'tick'")
    ]


def test_a_quote_missing_its_ask_is_flagged_not_filled_with_zero() -> None:
    table = _events("quote", value_a=np.array([100.0, 100.1]), value_b=np.array([100.2, 100.3]))
    index = table.schema.get_field_index("value_b")
    one_sided = table.set_column(index, "value_b", pa.array([None, 100.3], type=pa.float64()))
    assert [(p.row, p.reason) for p in validate_normalized_events(one_sided)] == [
        (0, "quote requires value_b")
    ]


def test_a_trade_carrying_bar_fields_is_flagged() -> None:
    table = normalized_events_from_arrays(
        event_time=np.array([T0_NS]),
        available_at=np.array([T0_NS]),
        source_sequence=np.array([1]),
        instrument_id="US100.cash",
        source_id="mt5",
        event_type="trade",
        values={"value_a": np.array([100.1]), "value_b": np.array([100.4])},
    )
    assert "trade must leave value_b null" in [p.reason for p in validate_normalized_events(table)]


def test_bar_ohlc_bounds_and_zero_prices_are_flagged() -> None:
    table = _events(
        "bar",
        value_a=np.array([100.0, 0.0]),
        value_b=np.array([100.0, 101.0]),
        value_c=np.array([99.0, 99.0]),
        value_d=np.array([100.5, 100.5]),
    )
    reasons = [(p.row, p.reason) for p in validate_normalized_events(table)]
    assert (0, "OHLC bounds violated") in reasons
    assert (1, "value_a must be finite and positive") in reasons


def test_availability_before_event_time_and_duplicate_sequence_are_flagged() -> None:
    table = normalized_events_from_arrays(
        event_time=np.array([T1_NS, T0_NS]),
        available_at=np.array([T0_NS, T0_NS]),
        source_sequence=np.array([7, 7]),
        instrument_id="US100.cash",
        source_id="mt5",
        event_type="quote",
        values={"value_a": np.array([100.0, 100.0]), "value_b": np.array([100.2, 100.2])},
    )
    reasons = validate_normalized_events(table)
    assert [p.reason for p in reasons if p.row == 0] == [
        "available_at precedes event_time",
        "duplicate (instrument, source_sequence)",
    ]
    assert sorted(p.row for p in reasons if p.reason.startswith("duplicate")) == [0, 1]


def _feature_table(
    values: list[list[float | None]], available: Sequence[Any] | None = None
) -> pa.Table:
    rows = len(values)
    times = [T0_NS + np.timedelta64(i, "m") for i in range(rows)]
    avail = available if available is not None else times
    return pa.table(
        {
            "event_time": pa.array(
                np.array(times, dtype="datetime64[ns]"), type=pa.timestamp("ns", tz="UTC")
            ),
            "available_at": pa.array(
                np.array(avail, dtype="datetime64[ns]"), type=pa.timestamp("ns", tz="UTC")
            ),
            "instrument_id": pa.array(["US100.cash"] * rows, type=pa.string()),
            "feature_set_id": pa.array(["m1-core"] * rows, type=pa.string()),
            "feature_version": pa.array(["v1"] * rows, type=pa.string()),
            "content_hash": pa.array(["abc123"] * rows, type=pa.string()),
            "schema_id": pa.array([FEATURE_ROW_SCHEMA_ID] * rows, type=pa.string()),
            "session_eligible": pa.array([True] * rows, type=pa.bool_()),
            "values": pa.array(
                values, type=pa.list_(pa.field("item", pa.float64(), nullable=True))
            ),
        },
        schema=FEATURE_ROW_SCHEMA,
    )


def test_valid_feature_rows_allow_explicit_nulls_for_warm_up() -> None:
    table = _feature_table([[None, 1.5], [2.0, 2.5]])
    assert validate_feature_rows(table, ["ema_20", "atr_14"]) == []
    assert table.column("values").to_pylist() == [[None, 1.5], [2.0, 2.5]]


def test_feature_width_mismatch_is_a_schema_error_not_a_row_defect() -> None:
    table = _feature_table([[1.0, 2.0]])
    with pytest.raises(ValueError, match="expected 3"):
        validate_feature_rows(table, ["a", "b", "c"])


def test_nan_feature_value_is_refused_in_favour_of_null() -> None:
    table = _feature_table([[float("nan"), 1.0]])
    assert [p.reason for p in validate_feature_rows(table, ["a", "b"])] == [
        "feature value must be finite or null, not NaN or inf"
    ]


def test_feature_using_information_after_its_event_time_is_flagged() -> None:
    later = [T1_NS, T1_NS]
    table = _feature_table([[1.0], [2.0]], available=later)
    reasons = validate_feature_rows(table, ["a"])
    assert [p.row for p in reasons if "after its event_time" in p.reason] == [0]


def test_duplicate_decision_clock_row_is_flagged_on_every_occurrence() -> None:
    table = _feature_table([[1.0], [2.0]])
    times = pa.array(
        np.array([T0_NS, T0_NS], dtype="datetime64[ns]"), type=pa.timestamp("ns", tz="UTC")
    )
    table = _replace_column(table, "event_time", times)
    assert sorted(
        p.row for p in validate_feature_rows(table, ["a"]) if "duplicate" in p.reason
    ) == [0, 1]


def test_mixed_feature_sets_are_refused() -> None:
    table = _feature_table([[1.0], [2.0]])
    mixed = _replace_column(
        table, "feature_set_id", pa.array(["m1-core", "m5-core"], type=pa.string())
    )
    with pytest.raises(ValueError, match="one feature_set_id"):
        validate_feature_rows(mixed, ["a"])


def test_normalized_and_feature_tables_round_trip_through_parquet_and_polars(
    tmp_path: Path,
) -> None:
    pl = pytest.importorskip("polars")
    events = _bar_table()
    features = _feature_table([[None, 1.5], [2.0, 2.5]])
    for name, table in (("events", events), ("features", features)):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(table, path)
        back_arrow = pq.read_table(path)
        assert back_arrow.schema.equals(table.schema)
        assert back_arrow.equals(table)
        frame = pl.read_parquet(path)
        assert frame.height == table.num_rows
    polars_values = pl.read_parquet(tmp_path / "features.parquet")["values"].to_list()
    assert polars_values == [[None, 1.5], [2.0, 2.5]]
    assert pl.read_parquet(tmp_path / "events.parquet")["value_d"].to_list() == [100.5, 100.5]


def test_a_normalized_row_carrying_another_schema_id_is_flagged() -> None:
    table = _quote_table()
    foreign = _replace_column(
        table,
        "schema_id",
        pa.array(["market-event.v1", NORMALIZED_EVENT_SCHEMA_ID], type=pa.string()),
    )
    assert [(p.row, p.reason) for p in validate_normalized_events(foreign)] == [
        (0, f"schema_id must be {NORMALIZED_EVENT_SCHEMA_ID!r}")
    ]


def test_a_quote_carrying_a_size_is_flagged_because_size_is_unused_for_quotes() -> None:
    table = _quote_table()
    sized = _replace_column(table, "size", pa.array([5.0, None], type=pa.float64()))
    reasons = [(p.row, p.reason) for p in validate_normalized_events(sized)]
    assert reasons == [(0, "quote must leave size null")]


def test_a_table_with_another_layout_is_refused_not_misread() -> None:
    with pytest.raises(ValueError, match="does not match normalized-event.v1"):
        validate_normalized_events(_bar_table().select(["event_time"]))
    with pytest.raises(ValueError, match="does not match normalized-event.v1"):
        validate_normalized_events(_feature_table([[1.0]]))
    with pytest.raises(ValueError, match="does not match feature-row.v1"):
        validate_feature_rows(_bar_table(), ["a"])


def test_a_feature_table_written_with_an_element_list_child_name_is_accepted() -> None:
    table = _feature_table([[None, 1.5], [2.0, 2.5]])
    element_type = pa.list_(pa.field("element", pa.float64(), nullable=True))
    renamed_schema = pa.schema(
        [
            field.with_type(element_type) if field.name == "values" else field
            for field in FEATURE_ROW_SCHEMA
        ]
    )
    renamed = pa.Table.from_pylist(table.to_pylist(), schema=renamed_schema)
    assert renamed.schema.field("values").type == element_type
    assert validate_feature_rows(renamed, ["a", "b"]) == []
