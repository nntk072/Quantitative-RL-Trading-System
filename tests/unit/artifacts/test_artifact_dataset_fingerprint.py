"""Logical dataset fingerprint of validated normalized tables and the shared canonical encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from artifacts.dataset_fingerprint import DatasetFingerprintError, dataset_fingerprint
from artifacts.identity import canonical_json_line
from market_data.arrow_schemas import QUOTE_SCHEMA, validate_quotes

_T0 = 1_700_000_000_000_000_000
_MINUTE_NS = 60_000_000_000
_QUOTE_SCHEMA_ID = "market-event.v1"


def _quotes(rows: Sequence[tuple[float | None, float | None]]) -> pa.Table:
    """Build a normalized quote table with one row per (bid, ask) pair.

    Args:
        rows: Bid and ask per row; ``None`` is a missing quote side.

    Returns:
        Table with the QUOTE_SCHEMA columns.
    """
    count = len(rows)
    times = [_T0 + index * _MINUTE_NS for index in range(count)]
    columns: dict[str, Any] = {
        "event_time": pa.array(times, type=pa.int64()).cast(pa.timestamp("ns", tz="UTC")),
        "available_at": pa.array(times, type=pa.int64()).cast(pa.timestamp("ns", tz="UTC")),
        "source_sequence": pa.array(range(count), type=pa.int64()),
        "instrument_id": pa.array(["US100.cash"] * count, type=pa.string()),
        "source_id": pa.array(["mt5-export"] * count, type=pa.string()),
        "schema_id": pa.array([_QUOTE_SCHEMA_ID] * count, type=pa.string()),
        "bid": pa.array([bid for bid, _ in rows], type=pa.float64()),
        "ask": pa.array([ask for _, ask in rows], type=pa.float64()),
        "bid_size": pa.array([None] * count, type=pa.float64()),
        "ask_size": pa.array([None] * count, type=pa.float64()),
        "source_flags": pa.array([0] * count, type=pa.int32()),
    }
    return pa.Table.from_pydict(columns, schema=QUOTE_SCHEMA)


def _fingerprint(table: pa.Table, *, kind: str = "quote") -> str:
    """Fingerprint a quote table against the DATA-SCHEMAS quote contract.

    Args:
        table: Quote table to fingerprint.
        kind: Contract kind passed to the fingerprint.

    Returns:
        Hexadecimal digest.
    """
    return dataset_fingerprint(table, kind=kind, schema=QUOTE_SCHEMA, validate=validate_quotes)


_VALID = [(99.5, 99.6), (99.6, None), (None, 99.8), (99.7, 99.9)]


def _no_violations(_table: pa.Table) -> list[Any]:
    """Return no contract violations, for probing type encodings in isolation.

    Args:
        _table: Table being validated; unused.

    Returns:
        An empty list.
    """
    return []


def _array(values: list[Any], data_type: pa.DataType) -> pa.Array:
    """Build an Arrow array, interpreting integers as timestamps for timestamp types.

    Args:
        values: Python values; ``None`` is null.
        data_type: Target Arrow type.

    Returns:
        The array of ``data_type``.
    """
    if pa.types.is_timestamp(data_type):
        return pa.array(values, type=pa.int64()).cast(data_type)
    return pa.array(values, type=data_type)


def test_fingerprint_is_stable_across_repeated_calls() -> None:
    assert _fingerprint(_quotes(_VALID)) == _fingerprint(_quotes(_VALID))


def test_fingerprint_ignores_chunk_layout() -> None:
    table = _quotes(_VALID)
    split = pa.concat_tables([table.slice(0, 1), table.slice(1, 2), table.slice(3)])

    assert split.column("bid").num_chunks == 3
    assert table.column("bid").num_chunks == 1
    assert _fingerprint(split) == _fingerprint(table.combine_chunks())


def test_fingerprint_changes_with_a_value_a_null_or_the_row_order() -> None:
    base = _fingerprint(_quotes(_VALID))

    assert _fingerprint(_quotes([(99.5, 99.6), (99.6, None), (None, 99.8), (99.7, 99.95)])) != base
    assert _fingerprint(_quotes([(99.5, 99.6), (99.6, None), (None, 99.8), (None, 99.9)])) != base
    reordered = [_VALID[1], _VALID[0], *_VALID[2:]]
    assert _fingerprint(_quotes(reordered)) != base


def test_fingerprint_depends_on_the_contract_kind() -> None:
    assert _fingerprint(_quotes(_VALID), kind="quote") != _fingerprint(
        _quotes(_VALID), kind="trade"
    )


def test_empty_table_has_a_stable_digest_distinct_from_one_row() -> None:
    empty = _fingerprint(_quotes([]))

    assert empty == _fingerprint(_quotes([]))
    assert empty != _fingerprint(_quotes([(99.5, 99.6)]))


def test_table_that_breaks_its_contract_is_refused() -> None:
    crossed = _quotes([(99.5, 99.6), (100.0, 99.0)])

    with pytest.raises(DatasetFingerprintError, match="contract violations"):
        _fingerprint(crossed)


def test_table_with_another_schema_is_refused() -> None:
    wrong = pa.Table.from_pydict({"value": pa.array([1], type=pa.int64())})

    with pytest.raises(DatasetFingerprintError, match="does not match the quote schema"):
        _fingerprint(wrong)


def test_empty_kind_is_refused() -> None:
    with pytest.raises(DatasetFingerprintError, match="kind must be non-empty"):
        _fingerprint(_quotes(_VALID), kind="  ")


@pytest.mark.parametrize(
    ("data_type", "values"),
    [
        (pa.int16(), [1, -2, None]),
        (pa.float32(), [1.5, None, -0.0]),
        (pa.large_string(), ["ab", None, ""]),
        (pa.timestamp("s", tz="UTC"), [1, None, 3]),
    ],
)
def test_supported_physical_types_fingerprint_their_values(
    data_type: pa.DataType, values: list[Any]
) -> None:
    schema = pa.schema([pa.field("value", data_type, nullable=True)])
    table = pa.Table.from_pydict({"value": _array(values, data_type)}, schema=schema)
    other = pa.Table.from_pydict({"value": _array(values[::-1], data_type)}, schema=schema)

    first = dataset_fingerprint(table, kind="probe", schema=schema, validate=_no_violations)
    assert first != dataset_fingerprint(other, kind="probe", schema=schema, validate=_no_violations)


def test_unsupported_physical_type_is_refused_rather_than_hashed() -> None:
    schema = pa.schema([pa.field("flag", pa.bool_(), nullable=True)])
    table = pa.Table.from_pydict({"flag": pa.array([True, None])}, schema=schema)

    with pytest.raises(DatasetFingerprintError, match="unsupported column type"):
        dataset_fingerprint(table, kind="probe", schema=schema, validate=_no_violations)


def test_canonical_line_sorts_keys_compacts_and_terminates_with_newline() -> None:
    assert canonical_json_line({"b": 1, "a": [1.0, None]}) == b'{"a":[1.0,null],"b":1}\n'


def test_canonical_line_keeps_non_finite_floats_as_json_extensions() -> None:
    assert canonical_json_line([float("nan"), float("inf")]) == b"[NaN,Infinity]\n"
