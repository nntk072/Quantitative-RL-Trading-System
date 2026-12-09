"""Logical fingerprint and content-addressed storage of ledger chunks.

The fingerprint must ignore chunk layout and change with any logical content. The
blob store must hold each manifest and chunk once, restore a ledger that evaluates
identically, and refuse tampered objects and unsafe indexes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactChecksumError
from evaluation.ledger import (
    EpisodeLedgerError,
    evaluate_episode_ledger,
    ledger_logical_fingerprint,
    open_episode_ledger,
    read_ledger_blob_index,
    restore_ledger_from_blobs,
    store_ledger_blobs,
)
from tests.unit.evaluation.ledger_engine_support import Fixture, lifecycle, snapshot, spec, write


def _fixture(name: str = "blobbed", *, equity_last: float = 104.0) -> Fixture:
    """Return a valid episode whose last equity value is adjustable.

    Args:
        name: Ledger directory name.
        equity_last: Final equity observation.

    Returns:
        The fixture.
    """
    return Fixture(
        name=name,
        spec=spec(n_sessions=1),
        equity=[100.0, 102.0, 101.0, equity_last],
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=4.0, net_pnl=4.0, complete=True),
        ],
        account_state=[snapshot(0, v, 100.0) for v in (100.0, 102.0, 101.0, equity_last)],
        breach_events=[],
    )


DIGEST = "a" * 64


def _blob_files(store: BlobStore) -> set[Path]:
    """List every stored object under a blob store.

    Args:
        store: Blob store.

    Returns:
        Paths of all objects.
    """
    return {p for p in store.root.rglob("*") if p.is_file()}


def test_fingerprint_ignores_chunk_layout(tmp_path: Path) -> None:
    fine = write(_fixture("fine"), tmp_path / "a", chunk_rows=1)
    coarse = write(_fixture("coarse"), tmp_path / "b", chunk_rows=1_000)

    assert open_episode_ledger(fine).identity != open_episode_ledger(coarse).identity
    assert ledger_logical_fingerprint(open_episode_ledger(fine)) == (
        ledger_logical_fingerprint(open_episode_ledger(coarse))
    )


def test_fingerprint_changes_with_any_logical_value(tmp_path: Path) -> None:
    base = ledger_logical_fingerprint(open_episode_ledger(write(_fixture("base"), tmp_path / "a")))
    changed = ledger_logical_fingerprint(
        open_episode_ledger(write(_fixture("changed", equity_last=104.5), tmp_path / "b"))
    )
    assert changed != base


def test_fingerprint_is_sensitive_to_run_level_fields_and_the_marker(tmp_path: Path) -> None:
    plain = _fixture("plain")
    relabelled = Fixture(
        name="relabelled",
        spec=spec(n_sessions=2),
        equity=plain.equity,
        trades=plain.trades,
        account_state=plain.account_state,
        breach_events=plain.breach_events,
    )
    legacy = Fixture(
        name="legacy",
        spec=spec(n_sessions=1),
        equity=plain.equity,
        trades=[lifecycle("p1", "open"), lifecycle("p1", "close", pnl=4.0, net_pnl=4.0)],
        account_state=plain.account_state,
        breach_events=plain.breach_events,
        extra={"trades_completion_marker_recorded": False},
    )
    base = ledger_logical_fingerprint(open_episode_ledger(write(plain, tmp_path / "a")))

    assert (
        ledger_logical_fingerprint(open_episode_ledger(write(relabelled, tmp_path / "b"))) != base
    )
    assert ledger_logical_fingerprint(open_episode_ledger(write(legacy, tmp_path / "c"))) != base


def test_store_and_restore_round_trip_evaluates_identically(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_fixture(), tmp_path / "src", chunk_rows=2)
    original = evaluate_episode_ledger(source)

    index_ref = store_ledger_blobs(source, store)
    restored = restore_ledger_from_blobs(index_ref.sha256, store, tmp_path / "restored")

    assert restored.identity == open_episode_ledger(source).identity
    assert restored.directory == tmp_path / "restored"
    assert evaluate_episode_ledger(restored.directory) == original


def test_index_describes_manifest_chunks_and_fingerprint(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_fixture(), tmp_path / "src", chunk_rows=2)
    ledger = open_episode_ledger(source)

    index = read_ledger_blob_index(store_ledger_blobs(source, store).sha256, store)

    assert index.ledger_identity == ledger.identity
    assert index.fingerprint == ledger_logical_fingerprint(ledger)
    assert index.manifest_sha256 == ledger.identity
    expected = sorted(
        (name, chunk.relative_path, chunk.sha256)
        for name, chunks in ledger.table_chunks.items()
        for chunk in chunks
    )
    assert sorted((c.table, c.relative_path, c.sha256) for c in index.chunks) == expected


def test_identical_ledgers_share_every_blob(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    first = store_ledger_blobs(write(_fixture("one"), tmp_path / "a"), store)
    before = _blob_files(store)

    second = store_ledger_blobs(write(_fixture("two"), tmp_path / "b"), store)

    assert second == first
    assert _blob_files(store) == before


def test_changed_chunk_adds_only_the_new_blobs(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    store_ledger_blobs(write(_fixture("one"), tmp_path / "a"), store)
    before = _blob_files(store)

    store_ledger_blobs(write(_fixture("two", equity_last=110.0), tmp_path / "b"), store)

    added = _blob_files(store) - before
    assert added
    assert len(added) < len(before)


def test_restore_refuses_a_tampered_blob_and_removes_the_partial_directory(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    index_ref = store_ledger_blobs(write(_fixture(), tmp_path / "src"), store)
    index_entry = read_ledger_blob_index(index_ref.sha256, store)
    victim = store.path_for(index_entry.chunks[0].sha256)
    os.chmod(victim, 0o644)
    victim.write_bytes(victim.read_bytes() + b"tamper")

    with pytest.raises(ArtifactChecksumError):
        restore_ledger_from_blobs(index_ref.sha256, store, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_restore_refuses_a_non_empty_destination(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    index_ref = store_ledger_blobs(write(_fixture(), tmp_path / "src"), store)
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(EpisodeLedgerError, match="new or empty"):
        restore_ledger_from_blobs(index_ref.sha256, store, destination)
    assert (destination / "keep.txt").exists()


def test_store_refuses_a_chunk_that_no_longer_matches_its_manifest(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_fixture(), tmp_path / "src")
    chunk = next((source / "equity").glob("part-*.parquet"))
    chunk.write_bytes(chunk.read_bytes() + b"x")

    with pytest.raises(EpisodeLedgerError, match="checksum mismatch"):
        store_ledger_blobs(source, store)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"schema_version": "other"}, "unsupported schema"),
        (
            {
                "schema_version": "qrl.episode_ledger_blob_index.v1",
                "fingerprint": DIGEST,
                "ledger_identity": DIGEST,
                "manifest_sha256": DIGEST,
                "chunks": [{"table": "unknown", "path": "x", "sha256": DIGEST, "rows": 1}],
            },
            "unknown table",
        ),
        (
            {
                "schema_version": "qrl.episode_ledger_blob_index.v1",
                "fingerprint": DIGEST,
                "ledger_identity": DIGEST,
                "manifest_sha256": DIGEST,
                "chunks": [
                    {"table": "equity", "path": "../escape", "sha256": DIGEST, "rows": 1},
                ],
            },
            "escapes the ledger",
        ),
    ],
)
def test_restore_refuses_malformed_or_unsafe_indexes(
    tmp_path: Path, payload: dict[str, Any], message: str
) -> None:
    store = BlobStore(tmp_path / "blobs")
    index_ref = store.put_bytes(json.dumps(payload).encode("utf-8"), media_type="application/json")

    with pytest.raises(EpisodeLedgerError, match=message):
        restore_ledger_from_blobs(index_ref.sha256, store, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_index_that_is_not_json_is_refused(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    index_ref = store.put_bytes(b"\xff not json", media_type="application/json")

    with pytest.raises(EpisodeLedgerError, match="not valid JSON"):
        read_ledger_blob_index(index_ref.sha256, store)
