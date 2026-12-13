"""Repository-wide logical fingerprint of a validated normalized table.

The fingerprint digests the logical content of one table: its contract kind,
physical schema, row count, and, per column, every value and null flag in row
order. Chunk boundaries, batch sizes, and the file that stored the rows do not
affect it. Values are compared bit for bit, and a null is distinct from any
stored value.

The fingerprint is defined only for tables that pass their DATA-SCHEMAS
validator. A table that breaks its contract is refused rather than hashed,
because a digest of rejected rows would identify data the contract does not
accept. Callers quarantine the rejected rows before fingerprinting.

This module takes the validator as an argument so that ``artifacts`` does not
import ``market_data``. It is not re-exported from ``artifacts/__init__`` so
that importing the artifact store does not load Arrow.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]

from .identity import canonical_json_line

DATASET_FINGERPRINT_SCHEMA: Final = "qrl.logical_dataset_fingerprint.v1"

ContractValidator = Callable[[pa.Table], Sequence[Any]]
"""Returns the contract violations of a table; an empty sequence means the table is valid."""


class DatasetFingerprintError(ValueError):
    """A table cannot be fingerprinted: wrong schema, contract violations, or an unsupported type."""


def dataset_fingerprint(
    table: pa.Table,
    *,
    kind: str,
    schema: pa.Schema,
    validate: ContractValidator,
) -> str:
    """Return the SHA-256 of the logical content of a table that passes its contract.

    Args:
        table: Normalized table to fingerprint, in logical row order.
        kind: Contract kind, such as ``quote`` or ``bar``. It is part of the digest.
        schema: Physical schema the table must carry, including nullability.
        validate: DATA-SCHEMAS validator for ``kind``.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Raises:
        DatasetFingerprintError: If the kind is empty, the schema differs, the table
            violates its contract, or a column type cannot be hashed exactly.
    """
    if not kind.strip():
        raise DatasetFingerprintError("dataset kind must be non-empty")
    if not table.schema.equals(schema, check_metadata=False):
        raise DatasetFingerprintError(f"table does not match the {kind} schema")
    violations = validate(table)
    if violations:
        raise DatasetFingerprintError(
            f"{kind} table has {len(violations)} contract violations; quarantine them first"
        )

    digest = hashlib.sha256()
    digest.update(
        canonical_json_line(
            {
                "fingerprint_schema": DATASET_FINGERPRINT_SCHEMA,
                "kind": kind,
                "rows": table.num_rows,
                "columns": [[field.name, str(field.type), field.nullable] for field in schema],
            }
        )
    )
    for field in schema:
        nulls = hashlib.sha256()
        values = hashlib.sha256()
        for chunk in table.column(field.name).chunks:
            nulls.update(_null_bytes(chunk))
            values.update(_value_bytes(chunk, field.type))
        digest.update(
            canonical_json_line(
                {"column": field.name, "nulls": nulls.hexdigest(), "values": values.hexdigest()}
            )
        )
    return digest.hexdigest()


def _null_bytes(chunk: pa.Array) -> bytes:
    """Return one byte per row, set to 1 where the value is null.

    Args:
        chunk: One Arrow chunk of a column.

    Returns:
        Null flags in row order.
    """
    return np.asarray(chunk.is_null().to_numpy(zero_copy_only=False), dtype=np.uint8).tobytes()


def _value_bytes(chunk: pa.Array, data_type: pa.DataType) -> bytes:
    """Return the little-endian value bytes of one chunk, with nulls written as zero or empty.

    Args:
        chunk: One Arrow chunk of a column.
        data_type: Physical type of the column.

    Returns:
        Value bytes in row order. The null flags are hashed separately.

    Raises:
        DatasetFingerprintError: If the type has no exact byte encoding here.
    """
    if pa.types.is_timestamp(data_type):
        return _numeric_bytes(chunk.cast(pa.int64()).fill_null(0), "<i8")
    if pa.types.is_signed_integer(data_type):
        return _numeric_bytes(chunk.fill_null(0), f"<i{data_type.bit_width // 8}")
    if pa.types.is_floating(data_type) and data_type.bit_width in (32, 64):
        return _numeric_bytes(chunk.fill_null(0.0), f"<f{data_type.bit_width // 8}")
    if pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
        return b"".join(_length_prefixed(value) for value in chunk.to_pylist())
    raise DatasetFingerprintError(f"unsupported column type for fingerprint: {data_type}")


def _numeric_bytes(values: pa.Array, dtype: str) -> bytes:
    """Return a fixed-width numeric array as little-endian bytes.

    Args:
        values: Numeric array with no nulls.
        dtype: NumPy dtype string with explicit little-endian byte order.

    Returns:
        The raw bytes in row order.
    """
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.dtype(dtype)).tobytes()


def _length_prefixed(value: str | None) -> bytes:
    """Encode one string with an 8-byte length so that concatenation stays unambiguous.

    Args:
        value: Stored string, or ``None`` for a null, which is encoded as empty.

    Returns:
        Length prefix followed by the UTF-8 bytes.
    """
    raw = (value or "").encode("utf-8")
    return len(raw).to_bytes(8, "little") + raw
