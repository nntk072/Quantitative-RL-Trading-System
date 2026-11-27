"""Chunked episode ledgers as retained artifacts: file index, compaction, and tamper detection.

The ledger writer, reader, and compaction live in ``evaluation.ledger``. These tests
check the artifact-store contract for a ledger directory: every chunk and the manifest
are listed by the file index, compaction keeps the logical fingerprint while reducing
the chunk count, and an altered or unlisted file is refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.integrity import (
    ArtifactChecksumError,
    ArtifactIntegrityError,
    verify_file_index,
    write_file_index,
)
from evaluation.ledger import (
    EpisodeLedgerError,
    compact_episode_ledger,
    evaluate_episode_ledger,
    ledger_logical_fingerprint,
    open_episode_ledger,
)
from tests.unit.evaluation.ledger_engine_support import Fixture, lifecycle, snapshot, spec, write

_EQUITY = [100.0, 102.0, 101.0, 103.0, 104.0, 104.5]


def _episode(name: str = "retained") -> Fixture:
    """Return a six-bar episode with one completed position.

    Args:
        name: Ledger directory name under the run directory.

    Returns:
        The fixture.
    """
    return Fixture(
        name=name,
        spec=spec(n_sessions=1),
        equity=_EQUITY,
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=4.5, net_pnl=4.5, complete=True),
        ],
        account_state=[snapshot(0, value, 100.0) for value in _EQUITY],
        breach_events=[],
    )


def _parquet_chunks(index: dict[str, Path]) -> list[str]:
    """Return the indexed chunk paths of a ledger run directory.

    Args:
        index: Mapping returned by ``verify_file_index``.

    Returns:
        Sorted relative paths ending in ``.parquet``.
    """
    return sorted(path for path in index if path.endswith(".parquet"))


def test_chunked_ledger_run_directory_is_listed_and_verified_by_its_file_index(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    directory = write(_episode(), run, chunk_rows=2)
    write_file_index(run)

    indexed = verify_file_index(run)

    assert "retained/ledger.json" in indexed
    assert len(_parquet_chunks(indexed)) >= 3
    assert not evaluate_episode_ledger(directory).is_invalid


def test_compaction_reduces_chunks_keeps_the_fingerprint_and_is_indexed(tmp_path: Path) -> None:
    source = write(_episode(), tmp_path / "source", chunk_rows=1)
    source_fingerprint = ledger_logical_fingerprint(open_episode_ledger(source))

    report = compact_episode_ledger(source, tmp_path / "compacted", chunk_rows=1_000)
    write_file_index(report.directory)

    assert report.fingerprint == source_fingerprint
    assert sum(report.chunks_after.values()) < sum(report.chunks_before.values())
    assert len(_parquet_chunks(verify_file_index(report.directory))) == sum(
        report.chunks_after.values()
    )


def test_altered_retained_chunk_is_reported_by_the_index_and_refused_by_the_reader(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    directory = write(_episode(), run, chunk_rows=2)
    write_file_index(run)
    chunk = run / _parquet_chunks(verify_file_index(run))[0]
    chunk.write_bytes(chunk.read_bytes() + b"tamper")

    with pytest.raises(ArtifactChecksumError):
        verify_file_index(run)
    with pytest.raises(EpisodeLedgerError, match="checksum mismatch"):
        evaluate_episode_ledger(directory)


def test_unlisted_file_added_to_a_retained_ledger_is_refused(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write(_episode(), run, chunk_rows=2)
    write_file_index(run)
    (run / "retained" / "unlisted.parquet").write_bytes(b"not indexed")

    with pytest.raises(ArtifactIntegrityError, match="unlisted files"):
        verify_file_index(run)
