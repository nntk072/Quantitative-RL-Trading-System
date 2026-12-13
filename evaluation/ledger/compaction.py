"""Compact the small chunks of an episode ledger into fuller chunks.

Compaction writes a new ledger directory. It never edits a committed ledger in
place, because committed chunks are immutable and their hashes are pinned by the
manifest. Rows keep their order and their index values. Only the chunk layout
changes, so the logical fingerprint is preserved and is verified after the write.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .chunks import ChunkedTableWriter, TableLayout
from .fingerprint import ledger_logical_fingerprint
from .reader import DEFAULT_BATCH_ROWS, open_episode_ledger
from .schema import DEFAULT_CHUNK_ROWS, LEDGER_TABLES, MANIFEST_NAME, EpisodeLedgerError
from .writer import new_ledger_directory, write_committed_ledger


@dataclass(frozen=True)
class CompactionReport:
    """Outcome of one compaction.

    Attributes:
        directory: Destination ledger directory, committed and verified.
        rows: Row total per logical table, identical in source and destination.
        chunks_before: Chunk count per table in the source ledger.
        chunks_after: Chunk count per table in the compacted ledger.
        fingerprint: Logical fingerprint shared by source and destination.
    """

    directory: Path
    rows: Mapping[str, int]
    chunks_before: Mapping[str, int]
    chunks_after: Mapping[str, int]
    fingerprint: str


def compact_episode_ledger(
    source: str | Path,
    destination: str | Path,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> CompactionReport:
    """Rewrite a committed ledger with full chunks of ``chunk_rows`` rows.

    Every source chunk is checksum-verified while it is streamed. The destination
    is committed by its manifest, which is written last, and its logical
    fingerprint must equal the source fingerprint. On a mismatch the new manifest
    is removed, so the destination is left as an incomplete write.

    Args:
        source: Committed ledger directory to read. It is not modified.
        destination: New or empty directory for the compacted ledger.
        chunk_rows: Maximum rows per compacted chunk, strictly positive.
        batch_rows: Maximum rows decoded per source batch.

    Returns:
        The compaction report.

    Raises:
        EpisodeLedgerError: If the chunk size is invalid, the destination is not empty,
            the source fails validation, or the compacted fingerprint differs.
    """
    if chunk_rows <= 0:
        raise EpisodeLedgerError("chunk_rows must be positive")
    original = open_episode_ledger(source)
    source_fingerprint = ledger_logical_fingerprint(original, batch_rows=batch_rows)

    root = new_ledger_directory(destination)
    layouts: dict[str, TableLayout] = {}
    for name in LEDGER_TABLES:
        writer = ChunkedTableWriter(root, name, chunk_rows=chunk_rows)
        for batch in original.iter_batches(name, batch_rows=batch_rows):
            writer.write(batch)
        layouts[name] = writer.close()
    write_committed_ledger(
        root,
        original.spec,
        breach_events_recorded=original.breach_events_recorded,
        trades_completion_marker_recorded=original.trades_completion_marker_recorded,
        tables=layouts,
    )

    compacted = open_episode_ledger(root)
    compacted_fingerprint = ledger_logical_fingerprint(compacted, batch_rows=batch_rows)
    if compacted_fingerprint != source_fingerprint:
        (root / MANIFEST_NAME).unlink()
        raise EpisodeLedgerError("compacted ledger differs from its source")
    return CompactionReport(
        directory=root,
        rows=dict(original.table_rows),
        chunks_before={name: len(original.table_chunks[name]) for name in LEDGER_TABLES},
        chunks_after={name: len(layouts[name][1]) for name in LEDGER_TABLES},
        fingerprint=compacted_fingerprint,
    )
