"""Read chunked episode ledgers with bounded memory and verified bytes.

``open_episode_ledger`` validates the manifest. ``EpisodeLedger.iter_batches``
then streams one table chunk at a time. Before a chunk is decoded its SHA-256,
row count, schema, and index contiguity are checked, and the table total is
checked when iteration ends. Any mismatch raises :class:`EpisodeLedgerError`
rather than yielding partial data.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from artifacts.identity import file_sha256

from .schema import (
    INDEX_COLUMNS,
    LEDGER_SCHEMA_VERSION,
    LEDGER_TABLES,
    MANIFEST_NAME,
    TABLE_SCHEMAS,
    TRADES_COMPLETION_MARKER_KEY,
    EpisodeLedgerError,
    EpisodeLedgerSpec,
)

DEFAULT_BATCH_ROWS = 65_536


@dataclass(frozen=True)
class LedgerChunk:
    """One verified-on-read Parquet chunk of a ledger table.

    Attributes:
        relative_path: Chunk path relative to the ledger directory.
        sha256: Expected SHA-256 of the chunk bytes.
        rows: Expected number of rows in the chunk.
    """

    relative_path: str
    sha256: str
    rows: int


@dataclass(frozen=True)
class EpisodeLedger:
    """An opened episode ledger whose manifest has been validated.

    Attributes:
        directory: Ledger directory.
        spec: Run-level fields from the manifest.
        breach_events_recorded: Whether breach events were recorded for this run.
        trades_completion_marker_recorded: Whether trade rows carry a completion marker.
            ``False`` for legacy records, where completion is inferred from the events.
        identity: SHA-256 of the manifest bytes, which pin every listed chunk hash.
        table_rows: Declared row count per logical table.
        table_chunks: Declared chunks per logical table, in order.
    """

    directory: Path
    spec: EpisodeLedgerSpec
    breach_events_recorded: bool
    trades_completion_marker_recorded: bool
    identity: str
    table_rows: Mapping[str, int]
    table_chunks: Mapping[str, tuple[LedgerChunk, ...]]

    def iter_batches(
        self, table: str, *, batch_rows: int = DEFAULT_BATCH_ROWS
    ) -> Iterator[pa.RecordBatch]:
        """Stream one table as record batches after verifying each chunk.

        Args:
            table: Logical table name, one of the ledger tables.
            batch_rows: Maximum rows decoded per batch, strictly positive.

        Yields:
            Record batches in source order with the table's typed schema.

        Raises:
            EpisodeLedgerError: On an unknown table, a missing or altered chunk, a schema
                or row-count mismatch, a non-contiguous index, or a table total mismatch.
        """
        if table not in LEDGER_TABLES:
            raise EpisodeLedgerError(f"unknown ledger table: {table}")
        if batch_rows <= 0:
            raise EpisodeLedgerError("batch_rows must be positive")
        expected_schema = TABLE_SCHEMAS[table]
        index_name = INDEX_COLUMNS[table]
        next_index = 0
        for chunk in self.table_chunks[table]:
            path = self.resolve_chunk(chunk)
            if file_sha256(path) != chunk.sha256:
                raise EpisodeLedgerError(f"chunk checksum mismatch: {chunk.relative_path}")
            parquet = pq.ParquetFile(path)
            if _schema_signature(parquet.schema_arrow) != _schema_signature(expected_schema):
                raise EpisodeLedgerError(f"chunk schema mismatch: {chunk.relative_path}")
            if parquet.metadata.num_rows != chunk.rows:
                raise EpisodeLedgerError(f"chunk row count mismatch: {chunk.relative_path}")
            for batch in parquet.iter_batches(batch_size=batch_rows):
                index_column = batch.column(index_name)
                if index_column.null_count:
                    raise EpisodeLedgerError(f"{table} index contains nulls")
                values = index_column.to_numpy(zero_copy_only=False)
                expected = np.arange(next_index, next_index + batch.num_rows, dtype=np.int64)
                if not np.array_equal(values, expected):
                    raise EpisodeLedgerError(f"{table} index is not contiguous at {next_index}")
                next_index += batch.num_rows
                yield batch
        if next_index != self.table_rows[table]:
            raise EpisodeLedgerError(
                f"{table} row total {next_index} differs from manifest {self.table_rows[table]}"
            )

    def resolve_chunk(self, chunk: LedgerChunk) -> Path:
        """Resolve a chunk path and refuse paths that leave the ledger directory.

        Args:
            chunk: Declared chunk.

        Returns:
            Absolute path of the chunk file.

        Raises:
            EpisodeLedgerError: If the path is absolute, escapes the directory, or is missing.
        """
        relative = Path(chunk.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise EpisodeLedgerError(f"chunk path escapes the ledger: {chunk.relative_path}")
        path = self.directory / relative
        if not path.is_file():
            raise EpisodeLedgerError(f"chunk is missing: {chunk.relative_path}")
        return path


def open_episode_ledger(directory: str | Path) -> EpisodeLedger:
    """Open a committed episode ledger and validate its manifest.

    Args:
        directory: Ledger directory containing ``ledger.json``.

    Returns:
        The opened ledger. Chunk bytes are verified lazily by ``iter_batches``.

    Raises:
        EpisodeLedgerError: If the manifest is missing, is not the supported schema
            version, or has malformed fields.
    """
    root = Path(directory)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise EpisodeLedgerError(f"ledger manifest is missing (incomplete write?): {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EpisodeLedgerError(f"ledger manifest is unreadable: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise EpisodeLedgerError("ledger manifest must be a JSON object")
    if manifest.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise EpisodeLedgerError(
            f"unsupported ledger schema version: {manifest.get('schema_version')!r}"
        )
    spec = EpisodeLedgerSpec(
        initial_balance=_manifest_value(manifest, "initial_balance"),
        periods_per_year=_manifest_value(manifest, "periods_per_year"),
        n_sessions=_manifest_value(manifest, "n_sessions"),
        n_breach_sessions=_manifest_value(manifest, "n_breach_sessions"),
        breach_count=_manifest_value(manifest, "breach_count"),
        completed_data_split=_manifest_value(manifest, "completed_data_split"),
        account_state_trace_complete=_manifest_value(manifest, "account_state_trace_complete"),
    )
    breach_recorded = _manifest_value(manifest, "breach_events_recorded")
    if not isinstance(breach_recorded, bool):
        raise EpisodeLedgerError("breach_events_recorded must be a bool")
    marker_recorded = manifest.get(TRADES_COMPLETION_MARKER_KEY, True)
    if not isinstance(marker_recorded, bool):
        raise EpisodeLedgerError(f"{TRADES_COMPLETION_MARKER_KEY} must be a bool")
    tables = manifest.get("tables")
    if not isinstance(tables, dict) or set(tables) != set(LEDGER_TABLES):
        raise EpisodeLedgerError("manifest must declare exactly the ledger tables")
    table_rows: dict[str, int] = {}
    table_chunks: dict[str, tuple[LedgerChunk, ...]] = {}
    for name in LEDGER_TABLES:
        rows, chunks = _parse_table(name, tables[name])
        table_rows[name] = rows
        table_chunks[name] = chunks
    return EpisodeLedger(
        directory=root,
        spec=spec,
        breach_events_recorded=breach_recorded,
        trades_completion_marker_recorded=marker_recorded,
        identity=file_sha256(manifest_path),
        table_rows=table_rows,
        table_chunks=table_chunks,
    )


def _manifest_value(manifest: Mapping[str, Any], key: str) -> Any:
    """Return a required manifest field.

    Args:
        manifest: Parsed manifest object.
        key: Required key.

    Returns:
        The stored value.

    Raises:
        EpisodeLedgerError: If the key is absent.
    """
    if key not in manifest:
        raise EpisodeLedgerError(f"ledger manifest is missing field: {key}")
    return manifest[key]


def _parse_table(name: str, payload: Any) -> tuple[int, tuple[LedgerChunk, ...]]:
    """Validate one table entry of the manifest and its declared chunks.

    Args:
        name: Logical table name.
        payload: Manifest entry for the table.

    Returns:
        Declared row total and chunk descriptors.

    Raises:
        EpisodeLedgerError: If the entry is malformed or its chunk rows do not sum to the total.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
        raise EpisodeLedgerError(f"table {name} must declare a chunk list")
    rows = payload.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise EpisodeLedgerError(f"table {name} row total must be a nonnegative integer")
    chunks: list[LedgerChunk] = []
    for entry in payload["chunks"]:
        if not isinstance(entry, dict):
            raise EpisodeLedgerError(f"table {name} chunk entry must be an object")
        path, digest, count = entry.get("path"), entry.get("sha256"), entry.get("rows")
        if not isinstance(path, str) or not isinstance(digest, str):
            raise EpisodeLedgerError(f"table {name} chunk needs a path and sha256")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise EpisodeLedgerError(f"table {name} chunk rows must be a positive integer")
        chunks.append(LedgerChunk(relative_path=path, sha256=digest, rows=count))
    if sum(chunk.rows for chunk in chunks) != rows:
        raise EpisodeLedgerError(f"table {name} chunk rows do not sum to the declared total")
    return rows, tuple(chunks)


def _schema_signature(schema: pa.Schema) -> tuple[tuple[str, str], ...]:
    """Return column names and types, ignoring nullability and metadata.

    Args:
        schema: Arrow schema.

    Returns:
        Ordered ``(name, type)`` pairs.
    """
    return tuple((field.name, str(field.type)) for field in schema)
