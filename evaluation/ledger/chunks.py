"""Stream one ledger table into bounded Parquet chunks.

:class:`ChunkedTableWriter` accepts record batches in logical order and writes a
chunk each time ``chunk_rows`` rows are pending. Only the rows of the chunk being
filled are held in memory. Chunk boundaries fall at multiples of ``chunk_rows``, so
the output does not depend on how the input batches were sized.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from artifacts.identity import file_sha256

from .schema import TABLE_SCHEMAS, EpisodeLedgerError

ChunkDescriptor = dict[str, Any]
TableLayout = tuple[int, list[ChunkDescriptor]]


class ChunkedTableWriter:
    """Write one ledger table from a stream of record batches in bounded chunks.

    Only the rows of the chunk being filled are held in memory. Chunk boundaries
    fall at multiples of ``chunk_rows`` in the logical row order, so the output
    does not depend on how the input batches were sized.
    """

    def __init__(self, root: Path, name: str, *, chunk_rows: int) -> None:
        """Bind the writer to one table of a ledger directory.

        Args:
            root: Ledger directory; the table subdirectory is created on the first chunk.
            name: Logical table name.
            chunk_rows: Maximum rows per chunk, strictly positive.

        Raises:
            EpisodeLedgerError: If the table name is unknown or the chunk size is invalid.
        """
        if name not in TABLE_SCHEMAS:
            raise EpisodeLedgerError(f"unknown ledger table: {name}")
        if chunk_rows <= 0:
            raise EpisodeLedgerError("chunk_rows must be positive")
        self._root = root
        self._name = name
        self._chunk_rows = chunk_rows
        self._pending: list[pa.RecordBatch] = []
        self._pending_rows = 0
        self._rows = 0
        self._descriptors: list[ChunkDescriptor] = []

    def write(self, batch: pa.RecordBatch) -> None:
        """Append one batch, writing every chunk that is now full.

        Args:
            batch: Rows in logical order with the table's typed schema.

        Raises:
            EpisodeLedgerError: If the batch schema differs from the table schema.
        """
        if not batch.schema.equals(TABLE_SCHEMAS[self._name], check_metadata=False):
            raise EpisodeLedgerError(f"batch schema does not match table {self._name}")
        if batch.num_rows == 0:
            return
        self._pending.append(batch)
        self._pending_rows += batch.num_rows
        self._rows += batch.num_rows
        while self._pending_rows >= self._chunk_rows:
            self._flush(self._chunk_rows)

    def close(self) -> TableLayout:
        """Flush the final partial chunk and return the table layout.

        Returns:
            Row total and chunk descriptors in logical order.
        """
        if self._pending_rows:
            self._flush(self._pending_rows)
        return self._rows, self._descriptors

    def _flush(self, count: int) -> None:
        """Write the first ``count`` pending rows as one chunk and keep the rest pending.

        Args:
            count: Number of pending rows to write, at most the pending total.
        """
        table = pa.Table.from_batches(self._pending, schema=TABLE_SCHEMAS[self._name])
        piece = table.slice(0, count)
        rest = table.slice(count)
        self._pending = rest.to_batches()
        self._pending_rows = rest.num_rows
        self._descriptors.append(write_piece(self._root, self._name, len(self._descriptors), piece))


def write_piece(root: Path, name: str, ordinal: int, piece: pa.Table) -> ChunkDescriptor:
    """Write one chunk through a temporary name and describe it.

    Args:
        root: Ledger directory.
        name: Logical table name.
        ordinal: Zero-based chunk position within the table.
        piece: Rows of this chunk.

    Returns:
        Chunk descriptor with relative path, SHA-256 and row count.
    """
    table_dir = root / name
    table_dir.mkdir(parents=True, exist_ok=True)
    final = table_dir / f"part-{ordinal:05d}.parquet"
    temporary = table_dir / f".part-{ordinal:05d}.parquet.tmp"
    pq.write_table(piece, temporary)
    os.replace(temporary, final)
    return {
        "path": final.relative_to(root).as_posix(),
        "sha256": file_sha256(final),
        "rows": piece.num_rows,
    }
