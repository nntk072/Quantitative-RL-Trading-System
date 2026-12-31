"""Normalized event and feature-row Arrow schemas with validators (DATA-SCHEMAS).

A normalized event is one row per quote, trade or completed bar, with a common header
(``event_time``, ``available_at``, ``source_sequence``, identities) and a small typed payload.
The payload is positional by ``event_type``, documented in :data:`PAYLOAD_FIELDS`, so that one
table can carry all three kinds without sentinel values: a field that does not apply is null.

A feature row is one decision-clock row of a named feature set. Its values are a list of nullable
float64 in the order declared by the feature-set manifest. A null element means missing (warm-up,
no data), never a sentinel zero. Feature rows must not use information after their event time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pyarrow as pa

from market_data.arrow_schemas import (
    DEPTH_EVENT_SCHEMA_ID,
    FEATURE_ROW_SCHEMA_ID,
    FUTURES_BAR_SCHEMA_ID,
    FUTURES_TRADE_SCHEMA_ID,
    LEGACY_DEPTH_EVENT_SCHEMA_ID,
    LEGACY_FUTURES_TRADE_SCHEMA_ID,
    NORMALIZED_EVENT_SCHEMA_ID,
    RowProblem,
    _as_ns,
    _column,
)
from market_data.schema_registry import require_layout

_UTC_NS = pa.timestamp("ns", tz="UTC")
FUTURES_ROLL_LEDGER_SCHEMA_ID = "futures-roll-ledger-v1"
FUTURES_ROLL_LEDGER_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("event_index", pa.int64(), nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("venue", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("source_scope", pa.string(), nullable=False),
        pa.field("coverage_status", pa.string(), nullable=False),
        pa.field("source_record_sha256", pa.string(), nullable=False),
    ]
)


def validate_futures_roll_ledger(table: pa.Table) -> list[RowProblem]:
    """Validate per-session source coverage rows for a futures roll ledger.

    Each row describes source-scope availability for one venue session. It does not
    prove source authenticity; that provenance is retained as unknown downstream.

    Args:
        table: Arrow table using :data:`FUTURES_ROLL_LEDGER_SCHEMA`.

    Returns:
        Row-specific validation failures.
    """
    require_layout(table, FUTURES_ROLL_LEDGER_SCHEMA, name=FUTURES_ROLL_LEDGER_SCHEMA_ID)
    problems: list[RowProblem] = []
    seen: set[str] = set()
    event_ns = _as_ns(table, "event_time")
    available_ns = _as_ns(table, "available_at")
    for index, row in enumerate(table.to_pylist()):
        if available_ns[index] < event_ns[index]:
            problems.append(RowProblem(index, "available_at precedes event_time"))
        if row["schema_id"] != FUTURES_ROLL_LEDGER_SCHEMA_ID:
            problems.append(RowProblem(index, "unsupported futures roll-ledger schema id"))
        if row["coverage_status"] not in {"observed", "gap"}:
            problems.append(RowProblem(index, "coverage_status must be observed or gap"))
        session_date = row["session_date"]
        try:
            from datetime import date

            if date.fromisoformat(session_date).isoformat() != session_date:
                raise ValueError
        except (TypeError, ValueError):
            problems.append(RowProblem(index, "session_date must be canonical YYYY-MM-DD"))
        if session_date in seen:
            problems.append(RowProblem(index, "session_date must be unique in the ledger"))
        seen.add(session_date)
        if not row["source_scope"].strip():
            problems.append(RowProblem(index, "source_scope must be non-empty"))
        if (
            not isinstance(row["source_record_sha256"], str)
            or len(row["source_record_sha256"]) != 64
        ):
            problems.append(RowProblem(index, "source_record_sha256 must be SHA-256"))
        elif any(char not in "0123456789abcdef" for char in row["source_record_sha256"]):
            problems.append(RowProblem(index, "source_record_sha256 must be lowercase hex"))
    return problems


FUTURES_BAR_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("received_at", _UTC_NS, nullable=True),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("source_sequence", pa.int64(), nullable=True),
        pa.field("source_flags", pa.int32(), nullable=True),
        pa.field("event_index", pa.int64(), nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("venue", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("channel_id", pa.string(), nullable=True),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("open_ticks", pa.int64(), nullable=False),
        pa.field("high_ticks", pa.int64(), nullable=False),
        pa.field("low_ticks", pa.int64(), nullable=False),
        pa.field("close_ticks", pa.int64(), nullable=False),
        pa.field("volume", pa.int64(), nullable=False),
    ]
)


def validate_futures_bars(table: pa.Table) -> list[RowProblem]:
    """Validate exact-tick futures bars and their completed-minute availability.

    Args:
        table: Arrow table using :data:`FUTURES_BAR_SCHEMA`.

    Returns:
        Row-specific validation failures; an empty list means the table is valid.

    Raises:
        ValueError: If the table does not use the registered futures-bar layout.
    """
    require_layout(table, FUTURES_BAR_SCHEMA, name=FUTURES_BAR_SCHEMA_ID)
    problems: list[RowProblem] = []
    event_ns = _as_ns(table, "event_time")
    available_ns = _as_ns(table, "available_at")
    rows = table.to_pylist()
    for row_index, row in enumerate(rows):
        if row["schema_id"] != FUTURES_BAR_SCHEMA_ID:
            problems.append(RowProblem(row_index, f"schema_id must be {FUTURES_BAR_SCHEMA_ID!r}"))
        if available_ns[row_index] < event_ns[row_index] + 60_000_000_000:
            problems.append(RowProblem(row_index, "available_at precedes minute close"))
        if (
            row["received_at"] is not None
            or row["source_sequence"] is not None
            or row["source_flags"] is not None
        ):
            problems.append(RowProblem(row_index, "OHLCV source metadata must remain null"))
        if row["channel_id"] is not None and (
            not isinstance(row["channel_id"], str) or not row["channel_id"].strip()
        ):
            problems.append(RowProblem(row_index, "channel_id must be null or a non-empty string"))
        if row["volume"] < 0:
            problems.append(RowProblem(row_index, "volume must be non-negative"))
        if row["high_ticks"] < max(row["open_ticks"], row["low_ticks"], row["close_ticks"]):
            problems.append(RowProblem(row_index, "OHLC bounds violated"))
        if row["low_ticks"] > min(row["open_ticks"], row["high_ticks"], row["close_ticks"]):
            problems.append(RowProblem(row_index, "OHLC bounds violated"))
    return problems


FUTURES_TRADE_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("received_at", _UTC_NS, nullable=False),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("source_sequence", pa.int64(), nullable=False),
        pa.field("event_index", pa.int64(), nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("venue", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("channel_id", pa.string(), nullable=True),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("price_ticks", pa.int64(), nullable=False),
        pa.field("quantity", pa.int64(), nullable=False),
        pa.field("source_flags", pa.int32(), nullable=False),
    ]
)
LEGACY_FUTURES_TRADE_SCHEMA = pa.schema(
    [
        pa.field(
            field.name, field.type, nullable=False if field.name == "channel_id" else field.nullable
        )
        for field in FUTURES_TRADE_SCHEMA
    ]
)

DEPTH_EVENT_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("received_at", _UTC_NS, nullable=False),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("source_sequence", pa.int64(), nullable=False),
        pa.field("event_index", pa.int64(), nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("venue", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("channel_id", pa.string(), nullable=True),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("record_type", pa.string(), nullable=False),
        pa.field("side", pa.string(), nullable=True),
        pa.field("level", pa.int32(), nullable=True),
        pa.field("order_id", pa.string(), nullable=True),
        pa.field("action", pa.string(), nullable=False),
        pa.field("price_ticks", pa.int64(), nullable=True),
        pa.field("quantity", pa.int64(), nullable=True),
        pa.field("source_flags", pa.int32(), nullable=False),
    ]
)
LEGACY_DEPTH_EVENT_SCHEMA = pa.schema(
    [
        pa.field(
            field.name, field.type, nullable=False if field.name == "channel_id" else field.nullable
        )
        for field in DEPTH_EVENT_SCHEMA
    ]
)

_DEPTH_RECORD_TYPES = frozenset({"snapshot", "delta", "reset"})
_DEPTH_SIDES = frozenset({"bid", "ask"})
_DEPTH_ACTIONS = frozenset({"snapshot", "add", "update", "delete", "cancel", "fill", "reset"})

EVENT_TYPES = frozenset({"quote", "trade", "bar"})

PAYLOAD_FIELDS: dict[str, tuple[str, ...]] = {
    # quote: value_a = bid, value_b = ask; size unused. A one-sided quote stays in the quote table
    # (QUOTE_SCHEMA), not in normalized events, so a normalized quote always has both sides.
    "quote": ("value_a", "value_b"),
    # trade: value_a = price, size = traded size when the source provides it.
    "trade": ("value_a",),
    # bar: value_a..value_d = open, high, low, close; size = volume when the source provides it.
    "bar": ("value_a", "value_b", "value_c", "value_d"),
}

NORMALIZED_EVENT_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("source_sequence", pa.int64(), nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("event_type", pa.string(), nullable=False),
        pa.field("value_a", pa.float64(), nullable=True),
        pa.field("value_b", pa.float64(), nullable=True),
        pa.field("value_c", pa.float64(), nullable=True),
        pa.field("value_d", pa.float64(), nullable=True),
        pa.field("size", pa.float64(), nullable=True),
    ]
)

FEATURE_ROW_SCHEMA = pa.schema(
    [
        pa.field("event_time", _UTC_NS, nullable=False),
        pa.field("available_at", _UTC_NS, nullable=False),
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("feature_set_id", pa.string(), nullable=False),
        pa.field("feature_version", pa.string(), nullable=False),
        pa.field("content_hash", pa.string(), nullable=False),
        pa.field("schema_id", pa.string(), nullable=False),
        pa.field("session_eligible", pa.bool_(), nullable=False),
        pa.field("values", pa.list_(pa.field("item", pa.float64(), nullable=True)), nullable=False),
    ]
)


def validate_normalized_events(table: pa.Table) -> list[RowProblem]:
    """Return rule violations for a normalized event table.

    Args:
        table: Table with the NORMALIZED_EVENT_SCHEMA columns.

    Returns:
        Every violation with its row index and reason; an empty list when the table is valid.

    Raises:
        ValueError: If the table layout is not NORMALIZED_EVENT_SCHEMA.
    """
    require_layout(table, NORMALIZED_EVENT_SCHEMA, name=NORMALIZED_EVENT_SCHEMA_ID)
    problems: list[RowProblem] = []
    event_ns = _as_ns(table, "event_time")
    avail_ns = _as_ns(table, "available_at")
    seq = _as_ns(table, "source_sequence")
    instr = _column(table, "instrument_id")
    kinds = table.column("event_type").to_pylist()
    schema_ids = table.column("schema_id").to_pylist()
    payload = {
        name: table.column(name).to_pylist()
        for name in ("value_a", "value_b", "value_c", "value_d", "size")
    }

    seen: dict[tuple[str, int], int] = {}
    dupes: set[tuple[str, int]] = set()
    for i in range(table.num_rows):
        key = (str(instr[i]), int(seq[i]))
        if key in seen:
            dupes.add(key)
        seen.setdefault(key, i)
    for i in range(table.num_rows):
        if schema_ids[i] != NORMALIZED_EVENT_SCHEMA_ID:
            problems.append(RowProblem(i, f"schema_id must be {NORMALIZED_EVENT_SCHEMA_ID!r}"))
        if avail_ns[i] < event_ns[i]:
            problems.append(RowProblem(i, "available_at precedes event_time"))
        if (str(instr[i]), int(seq[i])) in dupes:
            problems.append(RowProblem(i, "duplicate (instrument, source_sequence)"))
        kind = kinds[i]
        if kind not in EVENT_TYPES:
            problems.append(RowProblem(i, f"unknown event_type {kind!r}"))
            continue
        required = PAYLOAD_FIELDS[kind]
        for name in ("value_a", "value_b", "value_c", "value_d"):
            value = payload[name][i]
            if name in required and value is None:
                problems.append(RowProblem(i, f"{kind} requires {name}"))
            if name not in required and value is not None:
                problems.append(RowProblem(i, f"{kind} must leave {name} null"))
            if value is not None and not (math.isfinite(value) and value > 0):
                problems.append(RowProblem(i, f"{name} must be finite and positive"))
        size = payload["size"][i]
        if kind == "quote" and size is not None:
            problems.append(RowProblem(i, "quote must leave size null"))
        if size is not None and not (math.isfinite(size) and size >= 0):
            problems.append(RowProblem(i, "size must be finite and non-negative"))
        if kind == "bar" and all(
            payload[n][i] is not None for n in ("value_a", "value_b", "value_c", "value_d")
        ):
            o, h, lo, c = (payload[n][i] for n in ("value_a", "value_b", "value_c", "value_d"))
            if h < max(o, c, lo) or lo > min(o, c, h):
                problems.append(RowProblem(i, "OHLC bounds violated"))
    return sorted(problems, key=lambda p: p.row)


def validate_futures_trades(table: pa.Table) -> list[RowProblem]:
    """Check exact-tick trades and causal source identity.

    Args:
        table: Arrow table that must have :data:`FUTURES_TRADE_SCHEMA`.

    Returns:
        Row-indexed validation problems; an empty list means all trade rows are valid.

    Raises:
        ValueError: If the table does not have the declared futures trade layout.
    """
    schema_id = (
        str(table.column("schema_id")[0].as_py()) if table.num_rows else FUTURES_TRADE_SCHEMA_ID
    )
    expected_schema = (
        LEGACY_FUTURES_TRADE_SCHEMA
        if schema_id == LEGACY_FUTURES_TRADE_SCHEMA_ID
        else FUTURES_TRADE_SCHEMA
    )
    require_layout(table, expected_schema, name=schema_id)
    problems: list[RowProblem] = []
    event_ns = _as_ns(table, "event_time")
    received_ns = _as_ns(table, "received_at")
    available_ns = _as_ns(table, "available_at")
    sequence = _column(table, "source_sequence")
    event_index = _column(table, "event_index")
    identity_columns = {
        name: table.column(name).to_pylist()
        for name in ("instrument_id", "venue", "source_id", "channel_id", "schema_id")
    }
    quantities = _column(table, "quantity")
    flags = _column(table, "source_flags")
    seen: set[tuple[str, str, int, int]] = set()
    for row in range(table.num_rows):
        key = (
            identity_columns["source_id"][row],
            identity_columns["channel_id"][row],
            int(sequence[row]),
            int(event_index[row]),
        )
        if key in seen:
            problems.append(
                RowProblem(row, "duplicate (source_id, channel_id, source_sequence, event_index)")
            )
        seen.add(key)
        if available_ns[row] < received_ns[row]:
            problems.append(RowProblem(row, "available_at precedes received_at"))
        if available_ns[row] < event_ns[row]:
            problems.append(RowProblem(row, "available_at precedes event_time"))
        if int(sequence[row]) < 0:
            problems.append(RowProblem(row, "source_sequence must be non-negative"))
        if int(event_index[row]) < 0:
            problems.append(RowProblem(row, "event_index must be non-negative"))
        for name in ("instrument_id", "venue", "source_id"):
            value = identity_columns[name][row]
            if not isinstance(value, str) or not value.strip():
                problems.append(RowProblem(row, f"{name} must be non-empty"))
        channel = identity_columns["channel_id"][row]
        if channel is not None and (not isinstance(channel, str) or not channel.strip()):
            problems.append(RowProblem(row, "channel_id must be null or a non-empty string"))
        if identity_columns["schema_id"][row] != schema_id or schema_id not in {
            FUTURES_TRADE_SCHEMA_ID,
            LEGACY_FUTURES_TRADE_SCHEMA_ID,
        }:
            problems.append(
                RowProblem(row, "schema_id is unsupported for the futures trade layout")
            )
        if int(quantities[row]) <= 0:
            problems.append(RowProblem(row, "quantity must be positive"))
        if int(flags[row]) < 0:
            problems.append(RowProblem(row, "source_flags must be non-negative"))
    return sorted(problems, key=lambda problem: problem.row)


def validate_depth_events(table: pa.Table) -> list[RowProblem]:
    """Check futures depth snapshots, deltas, resets, and optional order identity.

    Args:
        table: Arrow table that must have :data:`DEPTH_EVENT_SCHEMA`.

    Returns:
        Row-indexed validation problems; an empty list means every book event is valid.

    Raises:
        ValueError: If the table does not have the declared depth-event layout.
    """
    schema_id = (
        str(table.column("schema_id")[0].as_py()) if table.num_rows else DEPTH_EVENT_SCHEMA_ID
    )
    expected_schema = (
        LEGACY_DEPTH_EVENT_SCHEMA
        if schema_id == LEGACY_DEPTH_EVENT_SCHEMA_ID
        else DEPTH_EVENT_SCHEMA
    )
    require_layout(table, expected_schema, name=schema_id)
    problems: list[RowProblem] = []
    event_ns = _as_ns(table, "event_time")
    received_ns = _as_ns(table, "received_at")
    available_ns = _as_ns(table, "available_at")
    sequence = _column(table, "source_sequence")
    event_index = _column(table, "event_index")
    identities = {
        name: table.column(name).to_pylist()
        for name in (
            "instrument_id",
            "venue",
            "source_id",
            "channel_id",
            "schema_id",
            "record_type",
            "side",
            "level",
            "order_id",
            "action",
        )
    }
    prices = table.column("price_ticks").to_pylist()
    quantities = table.column("quantity").to_pylist()
    flags = _column(table, "source_flags")
    seen: set[tuple[str, str, int, int]] = set()
    for row in range(table.num_rows):
        key = (
            identities["source_id"][row],
            identities["channel_id"][row],
            int(sequence[row]),
            int(event_index[row]),
        )
        if key in seen:
            problems.append(
                RowProblem(row, "duplicate (source_id, channel_id, source_sequence, event_index)")
            )
        seen.add(key)
        if available_ns[row] < received_ns[row]:
            problems.append(RowProblem(row, "available_at precedes received_at"))
        if available_ns[row] < event_ns[row]:
            problems.append(RowProblem(row, "available_at precedes event_time"))
        if int(sequence[row]) < 0:
            problems.append(RowProblem(row, "source_sequence must be non-negative"))
        if int(event_index[row]) < 0:
            problems.append(RowProblem(row, "event_index must be non-negative"))
        for name in ("instrument_id", "venue", "source_id"):
            value = identities[name][row]
            if not isinstance(value, str) or not value.strip():
                problems.append(RowProblem(row, f"{name} must be non-empty"))
        channel = identities["channel_id"][row]
        if channel is not None and (not isinstance(channel, str) or not channel.strip()):
            problems.append(RowProblem(row, "channel_id must be null or a non-empty string"))
        if identities["schema_id"][row] != schema_id or schema_id not in {
            DEPTH_EVENT_SCHEMA_ID,
            LEGACY_DEPTH_EVENT_SCHEMA_ID,
        }:
            problems.append(RowProblem(row, "schema_id is unsupported for the depth-event layout"))
        record_type = identities["record_type"][row]
        action = identities["action"][row]
        if record_type not in _DEPTH_RECORD_TYPES:
            problems.append(RowProblem(row, f"unknown record_type {record_type!r}"))
        if action not in _DEPTH_ACTIONS:
            problems.append(RowProblem(row, f"unknown action {action!r}"))
        if record_type == "snapshot" and action != "snapshot":
            problems.append(RowProblem(row, "snapshot record_type requires snapshot action"))
        if record_type == "delta" and action not in {
            "add",
            "update",
            "delete",
            "cancel",
            "fill",
        }:
            problems.append(RowProblem(row, "delta record_type requires a delta action"))
        if int(flags[row]) < 0:
            problems.append(RowProblem(row, "source_flags must be non-negative"))
        if action == "reset":
            if record_type != "reset":
                problems.append(RowProblem(row, "reset action requires reset record_type"))
            if (
                any(identities[name][row] is not None for name in ("side", "level", "order_id"))
                or prices[row] is not None
                or quantities[row] is not None
            ):
                problems.append(RowProblem(row, "reset action must not carry a book level"))
            continue
        if record_type == "reset":
            problems.append(RowProblem(row, "reset record_type requires reset action"))
        if identities["side"][row] not in _DEPTH_SIDES:
            problems.append(RowProblem(row, "book level side must be bid or ask"))
        order_id = identities["order_id"][row]
        if order_id is not None and (not isinstance(order_id, str) or not order_id.strip()):
            problems.append(RowProblem(row, "order_id must be non-empty when supplied"))
        level = identities["level"][row]
        has_order_id = isinstance(order_id, str) and bool(order_id)
        if level is None:
            if not has_order_id:
                problems.append(RowProblem(row, "missing depth level requires an actual order_id"))
        elif type(level) is not int or level < 0:
            problems.append(RowProblem(row, "book level must be a non-negative integer"))
        if prices[row] is None:
            problems.append(RowProblem(row, "book level requires price_ticks"))
        quantity = quantities[row]
        if quantity is None or quantity < 0 or (action != "delete" and quantity == 0):
            problems.append(
                RowProblem(row, "book level quantity must be positive (or zero on delete)")
            )
    return sorted(problems, key=lambda problem: problem.row)


def validate_feature_rows(table: pa.Table, feature_names: Sequence[str]) -> list[RowProblem]:
    """Return rule violations for a feature-row table of one feature set.

    The width of every row must equal the number of names declared by the feature-set manifest, or
    the table is rejected outright: a width mismatch is a schema error, not a row defect.

    Args:
        table: Table with the FEATURE_ROW_SCHEMA columns.
        feature_names: Output names in manifest order; only their count is checked here.

    Returns:
        Every per-row violation; an empty list when the table is valid.

    Raises:
        ValueError: If the table layout is not FEATURE_ROW_SCHEMA, a row's value width differs from
            the declared feature count, or the table mixes feature sets or feature versions.
    """
    require_layout(table, FEATURE_ROW_SCHEMA, name=FEATURE_ROW_SCHEMA_ID)
    problems: list[RowProblem] = []
    width = len(feature_names)
    sets = set(table.column("feature_set_id").to_pylist())
    versions = set(table.column("feature_version").to_pylist())
    if len(sets) > 1 or len(versions) > 1:
        raise ValueError(
            "feature-row table must contain one feature_set_id and one feature_version"
        )
    values_column: list[list[Any] | None] = table.column("values").to_pylist()
    for i, row in enumerate(values_column):
        if row is None or len(row) != width:
            raise ValueError(
                f"row {i} has width {None if row is None else len(row)}, expected {width}"
            )

    event_ns = _as_ns(table, "event_time")
    avail_ns = _as_ns(table, "available_at")
    instr = _column(table, "instrument_id")
    schema_ids = table.column("schema_id").to_pylist()
    hashes = table.column("content_hash").to_pylist()

    seen: dict[tuple[str, int], int] = {}
    dupes: set[tuple[str, int]] = set()
    for i in range(table.num_rows):
        key = (str(instr[i]), int(event_ns[i]))
        if key in seen:
            dupes.add(key)
        seen.setdefault(key, i)
    for i in range(table.num_rows):
        if avail_ns[i] > event_ns[i]:
            problems.append(
                RowProblem(i, "feature uses information available after its event_time")
            )
        if (str(instr[i]), int(event_ns[i])) in dupes:
            problems.append(RowProblem(i, "duplicate (instrument, event_time) for feature set"))
        if schema_ids[i] != FEATURE_ROW_SCHEMA_ID:
            problems.append(RowProblem(i, f"schema_id must be {FEATURE_ROW_SCHEMA_ID!r}"))
        if not str(hashes[i]):
            problems.append(RowProblem(i, "content_hash is required"))
        for value in values_column[i] or []:
            if value is not None and not math.isfinite(value):
                problems.append(
                    RowProblem(i, "feature value must be finite or null, not NaN or inf")
                )
                break
    return sorted(problems, key=lambda p: p.row)


def normalized_events_from_arrays(
    *,
    event_time: np.ndarray[Any, Any],
    available_at: np.ndarray[Any, Any],
    source_sequence: np.ndarray[Any, Any],
    instrument_id: str,
    source_id: str,
    event_type: str,
    values: dict[str, np.ndarray[Any, Any]],
) -> pa.Table:
    """Build a normalized event table for one event type from aligned arrays.

    Args:
        event_time: UTC event times as datetime64[ns] or int64 nanoseconds.
        available_at: UTC availability times, same length.
        source_sequence: Stable per-instrument tie-breakers, same length.
        instrument_id: Instrument identity for every row.
        source_id: Source identity for every row.
        event_type: One of EVENT_TYPES.
        values: Payload arrays by field name; fields not listed are null.

    Returns:
        A table with NORMALIZED_EVENT_SCHEMA. Missing payload entries stay null.
    """
    if event_type not in EVENT_TYPES:
        raise ValueError(f"unknown event_type {event_type!r}")
    rows = len(event_time)
    columns: dict[str, pa.Array] = {
        "event_time": pa.array(np.asarray(event_time).astype("datetime64[ns]"), type=_UTC_NS),
        "available_at": pa.array(np.asarray(available_at).astype("datetime64[ns]"), type=_UTC_NS),
        "source_sequence": pa.array(np.asarray(source_sequence, dtype=np.int64), type=pa.int64()),
        "instrument_id": pa.array([instrument_id] * rows, type=pa.string()),
        "source_id": pa.array([source_id] * rows, type=pa.string()),
        "schema_id": pa.array([NORMALIZED_EVENT_SCHEMA_ID] * rows, type=pa.string()),
        "event_type": pa.array([event_type] * rows, type=pa.string()),
    }
    for name in ("value_a", "value_b", "value_c", "value_d", "size"):
        if name in values:
            columns[name] = pa.array(
                np.asarray(values[name], dtype=np.float64), type=pa.float64(), from_pandas=False
            )
        else:
            columns[name] = pa.nulls(rows, type=pa.float64())
    return pa.table(columns, schema=NORMALIZED_EVENT_SCHEMA)


__all__ = [
    "DEPTH_EVENT_SCHEMA_ID",
    "FUTURES_BAR_SCHEMA_ID",
    "FUTURES_ROLL_LEDGER_SCHEMA",
    "FUTURES_ROLL_LEDGER_SCHEMA_ID",
    "DEPTH_EVENT_SCHEMA",
    "EVENT_TYPES",
    "FEATURE_ROW_SCHEMA",
    "FUTURES_TRADE_SCHEMA_ID",
    "FUTURES_TRADE_SCHEMA",
    "NORMALIZED_EVENT_SCHEMA",
    "PAYLOAD_FIELDS",
    "validate_depth_events",
    "validate_futures_trades",
    "validate_futures_roll_ledger",
    "normalized_events_from_arrays",
    "validate_feature_rows",
    "validate_normalized_events",
]
