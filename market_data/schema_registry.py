"""Physical layout identity for market-data Arrow schemas: signatures, fingerprints and layout checks (DATA-SCHEMAS).

A schema id such as ``market-event.v1`` does not by itself identify a physical layout: bars, quotes
and trades all carry it. The layout is what a reader must check. This module defines the canonical
layout of a schema (column order, names, types, nullability) and a stable fingerprint of it, so
that a changed layout is detected rather than read under an old identity.

Two details are deliberately ignored: schema and field metadata, and the name of a list's child
field. Arrow and Parquet writers disagree on that name (``item`` or ``element``), and it does not
change the stored values.
"""

from __future__ import annotations

import hashlib
import json
from typing import Final

import pyarrow as pa  # type: ignore[import-untyped]

LayoutSignature = tuple[tuple[str, str, bool], ...]
"""Column name, canonical type text and nullability, in column order."""

_FINGERPRINT_PREFIX: Final = "layout-sha256:"


def _type_key(data_type: pa.DataType) -> str:
    """Return a canonical text for an Arrow type that ignores list child names.

    Args:
        data_type: Arrow data type.

    Returns:
        Text that is equal for equal types, with list child names normalised away.
    """
    if pa.types.is_list(data_type):
        return f"list<{_type_key(data_type.value_type)}>"
    if pa.types.is_timestamp(data_type):
        return f"timestamp[{data_type.unit},{data_type.tz}]"
    return str(data_type)


def layout_signature(schema: pa.Schema) -> LayoutSignature:
    """Return the canonical layout of a schema.

    Args:
        schema: Arrow schema, or the schema of a table.

    Returns:
        One ``(name, type, nullable)`` triple per column, in column order. Metadata is excluded.
    """
    return tuple((field.name, _type_key(field.type), bool(field.nullable)) for field in schema)


def schema_fingerprint(schema: pa.Schema) -> str:
    """Return a stable SHA-256 fingerprint of a schema's canonical layout.

    Args:
        schema: Arrow schema to fingerprint.

    Returns:
        The fingerprint text, prefixed with ``layout-sha256:``.
    """
    payload = json.dumps(layout_signature(schema), separators=(",", ":"))
    return _FINGERPRINT_PREFIX + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _describe_mismatch(actual: LayoutSignature, expected: LayoutSignature) -> str:
    """Return a short reason why two layouts differ.

    Args:
        actual: Layout of the table being checked.
        expected: Layout the reader requires.

    Returns:
        A human-readable description of the first difference found.
    """
    actual_names = [name for name, _, _ in actual]
    expected_names = [name for name, _, _ in expected]
    if actual_names != expected_names:
        return f"columns {actual_names} differ from {expected_names}"
    for (name, a_type, a_null), (_, e_type, e_null) in zip(actual, expected, strict=True):
        if (a_type, a_null) != (e_type, e_null):
            return (
                f"column {name!r} is {a_type} nullable={a_null}, "
                f"expected {e_type} nullable={e_null}"
            )
    return "layouts differ"


def require_layout(table: pa.Table, expected: pa.Schema, *, name: str) -> None:
    """Fail closed unless a table has exactly the expected physical layout.

    Args:
        table: Table to check.
        expected: Schema the reader requires.
        name: Name of the expected layout, used in the error message.

    Raises:
        ValueError: If the column names, order, types or nullability differ from ``expected``.
    """
    actual = layout_signature(table.schema)
    wanted = layout_signature(expected)
    if actual != wanted:
        raise ValueError(
            f"table layout does not match {name}: {_describe_mismatch(actual, wanted)}"
        )


__all__ = [
    "LayoutSignature",
    "layout_signature",
    "require_layout",
    "schema_fingerprint",
]
