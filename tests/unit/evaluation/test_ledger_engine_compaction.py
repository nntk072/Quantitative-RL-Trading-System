"""Compaction of small ledger chunks: same rows, same fingerprint, fuller chunks.

Compaction writes a new ledger and never edits the source. The compacted ledger
must have the same logical content and the same evaluation outcome, with fewer
chunks, and the source must be left unchanged. A corrupt source must be refused
before any destination is created.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from evaluation.ledger import (
    EpisodeLedgerError,
    EpisodeMetrics,
    compact_episode_ledger,
    evaluate_episode_ledger,
    ledger_logical_fingerprint,
    open_episode_ledger,
)
from evaluation.ledger.schema import LEDGER_TABLES
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    lifecycle,
    same_value,
    snapshot,
    spec,
    write,
)


def _same_metrics(left: EpisodeMetrics | None, right: EpisodeMetrics | None) -> bool:
    """Compare two metric sets field by field, allowing floating-point rounding.

    Chunk layout changes the grouping of the streaming moments, so exact equality
    is not expected. Every other field must match.

    Args:
        left: First metric set, or ``None`` for an invalid episode.
        right: Second metric set.

    Returns:
        Whether the sets agree.
    """
    if left is None or right is None:
        return left is right
    return all(same_value(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))


def _small_chunk_fixture() -> Fixture:
    """Return a valid episode whose tables are split into many one- or two-row chunks.

    Returns:
        The fixture.
    """
    equity = [100.0, 101.0, 103.0, 102.0, 104.0, 107.0, 106.0]
    return Fixture(
        name="small_chunks",
        spec=spec(n_sessions=2, n_breach_sessions=1, breach_count=1),
        equity=equity,
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "tp_partial_close", pnl=1.0, net_pnl=1.0),
            lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True, position_net=4.0),
            lifecycle("p2", "open"),
            lifecycle("p2", "stop_close", pnl=-2.0, net_pnl=-2.0, complete=True),
        ],
        account_state=[snapshot(0, v, 100.0) for v in equity[:4]]
        + [snapshot(1, v, 102.0) for v in equity[4:]],
        breach_events=[{"session_id": 1}],
    )


def test_compaction_merges_chunks_and_preserves_content(tmp_path: Path) -> None:
    source = write(_small_chunk_fixture(), tmp_path / "src", chunk_rows=2)
    before = open_episode_ledger(source)
    source_record = evaluate_episode_ledger(source)

    report = compact_episode_ledger(source, tmp_path / "dst", chunk_rows=5)

    compacted = open_episode_ledger(report.directory)
    assert report.rows == dict(before.table_rows)
    assert compacted.table_rows == before.table_rows
    assert report.fingerprint == ledger_logical_fingerprint(before)
    assert report.chunks_before["equity"] == 4
    assert report.chunks_after["equity"] == 2
    for name in LEDGER_TABLES:
        assert report.chunks_after[name] <= report.chunks_before[name]
    compacted_record = evaluate_episode_ledger(report.directory)
    assert _same_metrics(compacted_record.metrics, source_record.metrics)
    assert compacted_record.status == source_record.status
    assert compacted_record.reasons == source_record.reasons
    assert compacted_record.ledger_identity != source_record.ledger_identity


def test_compaction_leaves_the_source_ledger_untouched(tmp_path: Path) -> None:
    source = write(_small_chunk_fixture(), tmp_path / "src", chunk_rows=1)
    identity = open_episode_ledger(source).identity
    chunk_files = sorted(p.relative_to(source).as_posix() for p in source.rglob("*.parquet"))

    compact_episode_ledger(source, tmp_path / "dst", chunk_rows=4)

    assert open_episode_ledger(source).identity == identity
    assert (
        sorted(p.relative_to(source).as_posix() for p in source.rglob("*.parquet")) == chunk_files
    )


def test_compacted_ledger_keeps_flags_and_fingerprint_of_legacy_marker(tmp_path: Path) -> None:
    fixture = Fixture(
        name="legacy_marker",
        spec=spec(n_sessions=1, trace_complete=False),
        equity=[100.0, 105.0, 104.0],
        trades=[lifecycle("p1", "open"), lifecycle("p1", "close", pnl=5.0, net_pnl=5.0)],
        extra={"trades_completion_marker_recorded": False},
    )
    source = write(fixture, tmp_path / "src", chunk_rows=1)
    original = open_episode_ledger(source)
    assert original.trades_completion_marker_recorded is False

    report = compact_episode_ledger(source, tmp_path / "dst", chunk_rows=10)

    compacted = open_episode_ledger(report.directory)
    assert compacted.trades_completion_marker_recorded is False
    assert _same_metrics(
        evaluate_episode_ledger(report.directory).metrics, evaluate_episode_ledger(source).metrics
    )


def test_empty_table_stays_empty_after_compaction(tmp_path: Path) -> None:
    fixture = Fixture(name="no_rows", spec=spec(n_sessions=1), equity=[100.0, 101.0])
    source = write(fixture, tmp_path / "src")

    report = compact_episode_ledger(source, tmp_path / "dst", chunk_rows=3)

    assert report.chunks_before["trades"] == 0
    assert report.chunks_after["trades"] == 0
    assert open_episode_ledger(report.directory).table_chunks["trades"] == ()


def test_compaction_refuses_a_non_empty_destination(tmp_path: Path) -> None:
    source = write(_small_chunk_fixture(), tmp_path / "src")
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "note.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(EpisodeLedgerError, match="new or empty"):
        compact_episode_ledger(source, destination)
    assert (destination / "note.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("chunk_rows", [0, -3])
def test_compaction_refuses_invalid_chunk_sizes(tmp_path: Path, chunk_rows: int) -> None:
    source = write(_small_chunk_fixture(), tmp_path / "src")

    with pytest.raises(EpisodeLedgerError, match="chunk_rows must be positive"):
        compact_episode_ledger(source, tmp_path / "dst", chunk_rows=chunk_rows)
    assert not (tmp_path / "dst").exists()


def test_corrupt_source_is_refused_before_any_destination_is_created(tmp_path: Path) -> None:
    source = write(_small_chunk_fixture(), tmp_path / "src", chunk_rows=2)
    chunk = next((source / "equity").glob("part-*.parquet"))
    chunk.write_bytes(chunk.read_bytes()[:-1] + b"\x00")

    with pytest.raises(EpisodeLedgerError, match="checksum mismatch"):
        compact_episode_ledger(source, tmp_path / "dst", chunk_rows=5)
    assert not (tmp_path / "dst").exists()
