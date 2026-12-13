"""Reanalysis of an episode from its retained ledger blobs, without retraining.

The source ledger is stored as content-addressed blobs and then removed. Reanalysis must
restore it from those blobs and recompute the same record. The restore must refuse a
tampered blob and leave no partial directory.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactChecksumError
from evaluation.ledger import (
    compact_episode_ledger,
    evaluate_episode_ledger,
    ledger_logical_fingerprint,
    open_episode_ledger,
    read_ledger_blob_index,
    store_ledger_blobs,
)
from evaluation.reanalysis.ledger_reanalysis import reanalyze_retained_ledger
from tests.unit.evaluation.ledger_engine_support import Fixture, lifecycle, snapshot, spec, write

_EQUITY = [100.0, 102.0, 101.0, 103.0, 104.0, 104.5]


def _traded_episode() -> Fixture:
    """Return a six-bar episode with one completed position.

    Returns:
        The fixture.
    """
    return Fixture(
        name="traded",
        spec=spec(n_sessions=1),
        equity=_EQUITY,
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=4.5, net_pnl=4.5, complete=True),
        ],
        account_state=[snapshot(index, value, 100.0) for index, value in enumerate(_EQUITY)],
        breach_events=[],
    )


def _no_trade_episode() -> Fixture:
    """Return a flat episode with no fills, which must stay a no-trade outcome.

    Returns:
        The fixture.
    """
    flat = [100.0] * 4
    return Fixture(
        name="flat",
        spec=spec(n_sessions=1),
        equity=flat,
        trades=[],
        account_state=[snapshot(index, value, 100.0) for index, value in enumerate(flat)],
        breach_events=[],
    )


def test_reanalysis_recomputes_the_original_record_after_the_source_is_removed(
    tmp_path: Path,
) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_traded_episode(), tmp_path / "source", chunk_rows=2)
    original = evaluate_episode_ledger(source)
    fingerprint = ledger_logical_fingerprint(open_episode_ledger(source))
    index_ref = store_ledger_blobs(source, store)
    shutil.rmtree(tmp_path / "source")

    result = reanalyze_retained_ledger(index_ref.sha256, store, tmp_path / "reanalysis")

    assert result.record == original
    assert result.fingerprint == fingerprint
    assert result.ledger_identity == open_episode_ledger(tmp_path / "reanalysis").identity


def test_reanalysis_from_a_compacted_source_gives_the_same_metrics(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    fine = write(_traded_episode(), tmp_path / "fine", chunk_rows=1)
    original = evaluate_episode_ledger(fine)
    compacted = compact_episode_ledger(fine, tmp_path / "compacted", chunk_rows=1_000)
    index_ref = store_ledger_blobs(compacted.directory, store)

    result = reanalyze_retained_ledger(index_ref.sha256, store, tmp_path / "reanalysis")

    assert result.fingerprint == compacted.fingerprint
    assert result.record.metrics == original.metrics
    assert result.record.status == original.status


def test_no_trade_episode_is_recomputed_as_a_no_trade_outcome(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_no_trade_episode(), tmp_path / "source", chunk_rows=2)
    original = evaluate_episode_ledger(source)
    index_ref = store_ledger_blobs(source, store)

    result = reanalyze_retained_ledger(index_ref.sha256, store, tmp_path / "reanalysis")

    assert result.record.is_no_trade
    assert result.record.status == original.status


def test_tampered_retained_blob_stops_reanalysis_and_leaves_no_destination(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    source = write(_traded_episode(), tmp_path / "source", chunk_rows=2)
    index_ref = store_ledger_blobs(source, store)
    victim = store.path_for(read_ledger_blob_index(index_ref.sha256, store).chunks[0].sha256)
    os.chmod(victim, 0o644)
    victim.write_bytes(victim.read_bytes() + b"tamper")

    with pytest.raises(ArtifactChecksumError):
        reanalyze_retained_ledger(index_ref.sha256, store, tmp_path / "reanalysis")
    assert not (tmp_path / "reanalysis").exists()
