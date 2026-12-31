"""Integrity of the chunked episode-ledger reader and writer.

The reader must fail closed on an incomplete write, a checksum or row-count change,
a missing or escaping chunk, a non-contiguous index, a schema change, or a
manifest that does not sum to its declared rows. A successful read must not
depend on chunk size.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from artifacts.identity import file_sha256
from evaluation.ledger import (
    EpisodeLedgerError,
    evaluate_episode_ledger,
    open_episode_ledger,
    write_episode_ledger,
)
from evaluation.ledger.schema import TABLE_SCHEMAS
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    lifecycle,
    snapshot,
    spec,
    write,
)


def _fixture(name: str = "reader_fixture") -> Fixture:
    """Return a small valid episode with several sessions and one closed position.

    Args:
        name: Ledger directory name.

    Returns:
        The fixture.
    """
    return Fixture(
        name=name,
        spec=spec(n_sessions=2),
        equity=[101.0, 99.0, 104.0, 102.0, 108.0],
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=8.0, net_pnl=8.0, complete=True),
        ],
        account_state=[
            snapshot(0, 101.0, 100.0),
            snapshot(0, 99.0, 100.0),
            snapshot(1, 104.0, 99.0),
            snapshot(1, 102.0, 99.0),
            snapshot(1, 108.0, 99.0),
        ],
        breach_events=[],
    )


def _manifest(directory: Path) -> dict[str, Any]:
    """Load a ledger manifest for direct edits in tamper tests.

    Args:
        directory: Ledger directory.

    Returns:
        Parsed manifest.
    """
    loaded: dict[str, Any] = json.loads((directory / "ledger.json").read_text(encoding="utf-8"))
    return loaded


def _save_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    """Write an edited manifest back in place.

    Args:
        directory: Ledger directory.
        manifest: Manifest to store.
    """
    (directory / "ledger.json").write_text(json.dumps(manifest), encoding="utf-8")


def _rewrite_chunk_with_manifest(
    directory: Path, table: str, columns: dict[str, list[Any]], *, rows: int
) -> None:
    """Replace the first chunk of a table with new content and update its manifest entry.

    The manifest hash and row count are updated, so the chunk passes checksum checks.
    The change must be caught by a different invariant, such as index contiguity.

    Args:
        directory: Ledger directory.
        table: Logical table name.
        columns: Column values for the replacement chunk.
        rows: Row count recorded for the replacement chunk.
    """
    manifest = _manifest(directory)
    entry = manifest["tables"][table]["chunks"][0]
    target = directory / entry["path"]
    pq.write_table(pa.Table.from_pydict(columns, schema=TABLE_SCHEMAS[table]), target)
    entry["sha256"] = file_sha256(target)
    entry["rows"] = rows
    manifest["tables"][table]["rows"] = sum(
        chunk["rows"] for chunk in manifest["tables"][table]["chunks"]
    )
    _save_manifest(directory, manifest)


def test_chunk_size_does_not_change_the_metrics(tmp_path: Path) -> None:
    """Every chunk layout yields the same outcome and metrics, up to rounding.

    Max drawdown and counts are exact. Means and variances use a pairwise merge
    whose rounding depends on the chunk boundaries, so they agree to a tight
    relative tolerance rather than bit for bit.

    Args:
        tmp_path: Pytest temporary directory.
    """
    records = [
        evaluate_episode_ledger(
            write(_fixture(name=f"chunk_{chunk_rows}"), tmp_path, chunk_rows=chunk_rows)
        )
        for chunk_rows in (1, 2, 3, 1_000_000)
    ]
    reference = records[-1]
    assert reference.metrics is not None
    for record in records:
        metrics = record.metrics
        assert metrics is not None
        assert record.status == reference.status
        assert record.reasons == reference.reasons
        assert metrics.max_drawdown == reference.metrics.max_drawdown
        assert metrics.n_trades == reference.metrics.n_trades
        assert metrics.time_to_ruin_sessions == reference.metrics.time_to_ruin_sessions
        assert metrics.sharpe == pytest.approx(reference.metrics.sharpe, rel=1e-12, abs=1e-12)
        assert metrics.daily_return_std_pct == pytest.approx(
            reference.metrics.daily_return_std_pct, rel=1e-12
        )


def test_batch_size_does_not_change_the_metrics(tmp_path: Path) -> None:
    """Decoding batches of different sizes within a chunk gives the same metrics.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path, chunk_rows=4)

    small = evaluate_episode_ledger(directory, batch_rows=1)
    large = evaluate_episode_ledger(directory, batch_rows=1_000)

    assert small.metrics is not None and large.metrics is not None
    assert small.metrics.max_drawdown == large.metrics.max_drawdown
    assert small.metrics.sharpe is not None and large.metrics.sharpe is not None
    assert math.isclose(small.metrics.sharpe, large.metrics.sharpe, rel_tol=1e-12, abs_tol=1e-12)


def test_ledger_identity_changes_with_content_and_layout(tmp_path: Path) -> None:
    """The identity pins the manifest, so content or chunk layout changes it.

    Args:
        tmp_path: Pytest temporary directory.
    """
    first = open_episode_ledger(write(_fixture("id_a"), tmp_path, chunk_rows=2))
    rechunked = open_episode_ledger(write(_fixture("id_b"), tmp_path, chunk_rows=1))
    changed_fixture = _fixture("id_c")
    changed = open_episode_ledger(
        write(
            Fixture(
                name="id_c",
                spec=changed_fixture.spec,
                equity=[101.0, 99.0, 104.0, 102.0, 109.0],
                trades=changed_fixture.trades,
                account_state=changed_fixture.account_state,
                breach_events=[],
            ),
            tmp_path,
            chunk_rows=2,
        )
    )

    assert first.identity != rechunked.identity
    assert first.identity != changed.identity


def test_writer_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    """Evidence is never overwritten: the writer requires a new or empty directory.

    Args:
        tmp_path: Pytest temporary directory.
    """
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "keep.txt").write_text("evidence", encoding="utf-8")

    with pytest.raises(EpisodeLedgerError, match="new or empty"):
        write_episode_ledger(target, _fixture().spec, equity=[101.0])
    assert sorted(p.name for p in target.iterdir()) == ["keep.txt"]


def test_missing_manifest_is_an_incomplete_write(tmp_path: Path) -> None:
    """Chunks without a manifest are an interrupted write and cannot be read.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    os.remove(directory / "ledger.json")

    with pytest.raises(EpisodeLedgerError, match="incomplete write"):
        open_episode_ledger(directory)


def test_altered_chunk_bytes_fail_the_checksum(tmp_path: Path) -> None:
    """A chunk whose bytes no longer match the manifest is refused before decoding.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    chunk = directory / _manifest(directory)["tables"]["equity"]["chunks"][0]["path"]
    pq.write_table(
        pa.Table.from_pydict(
            {"bar_index": [0, 1, 2, 3, 4], "equity": [1.0, 1.0, 1.0, 1.0, 1.0]},
            schema=TABLE_SCHEMAS["equity"],
        ),
        chunk,
    )

    with pytest.raises(EpisodeLedgerError, match="checksum mismatch"):
        evaluate_episode_ledger(directory)


def test_missing_chunk_is_refused(tmp_path: Path) -> None:
    """A chunk named by the manifest but absent from disk is refused.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path, chunk_rows=2)
    chunk = directory / _manifest(directory)["tables"]["equity"]["chunks"][1]["path"]
    os.remove(chunk)

    with pytest.raises(EpisodeLedgerError, match="chunk is missing"):
        evaluate_episode_ledger(directory)


def test_chunk_path_escaping_the_ledger_is_refused(tmp_path: Path) -> None:
    """A manifest entry that points outside the ledger directory is refused.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    manifest = _manifest(directory)
    manifest["tables"]["equity"]["chunks"][0]["path"] = "../outside.parquet"
    _save_manifest(directory, manifest)

    with pytest.raises(EpisodeLedgerError, match="escapes the ledger"):
        evaluate_episode_ledger(directory)


def test_non_contiguous_index_is_refused(tmp_path: Path) -> None:
    """A gap in the bar index means rows are missing, so the read is refused.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    _rewrite_chunk_with_manifest(
        directory,
        "equity",
        {"bar_index": [0, 1, 3, 4, 5], "equity": [101.0, 99.0, 104.0, 102.0, 108.0]},
        rows=5,
    )

    with pytest.raises(EpisodeLedgerError, match="not contiguous"):
        evaluate_episode_ledger(directory)


def test_table_total_must_match_the_chunks(tmp_path: Path) -> None:
    """A manifest whose table total disagrees with its chunk rows is refused at open.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    manifest = _manifest(directory)
    manifest["tables"]["equity"]["rows"] = 4
    _save_manifest(directory, manifest)

    with pytest.raises(EpisodeLedgerError, match="do not sum"):
        open_episode_ledger(directory)


def test_chunk_with_the_wrong_schema_is_refused(tmp_path: Path) -> None:
    """A chunk whose columns or types differ from the table schema is refused.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    manifest = _manifest(directory)
    entry = manifest["tables"]["equity"]["chunks"][0]
    target = directory / entry["path"]
    pq.write_table(
        pa.table(
            {
                "bar_index": pa.array([0, 1, 2, 3, 4], pa.int64()),
                "equity": pa.array([1.0, 2.0, 3.0, 4.0, 5.0], pa.float32()),
            }
        ),
        target,
    )
    entry["sha256"] = file_sha256(target)
    _save_manifest(directory, manifest)

    with pytest.raises(EpisodeLedgerError, match="schema mismatch"):
        evaluate_episode_ledger(directory)


def test_unsupported_schema_version_is_refused(tmp_path: Path) -> None:
    """A manifest from another schema version is refused rather than interpreted.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)
    manifest = _manifest(directory)
    manifest["schema_version"] = "qrl.episode_ledger.v0"
    _save_manifest(directory, manifest)

    with pytest.raises(EpisodeLedgerError, match="unsupported ledger schema"):
        open_episode_ledger(directory)


def test_identity_is_stable_when_the_same_ledger_is_read_twice(tmp_path: Path) -> None:
    """Reading does not modify the ledger, so repeated reads report the same identity.

    Args:
        tmp_path: Pytest temporary directory.
    """
    directory = write(_fixture(), tmp_path)

    first = evaluate_episode_ledger(directory)
    second = evaluate_episode_ledger(directory)

    assert first.ledger_identity == second.ledger_identity
    assert first.to_dict() == second.to_dict()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"type": "close", "pnl": "abc"}, "numeric ledger cell"),
        ({"type": None, "pnl": 1.0}, "no event type"),
        ({"type": "close", "position_complete": 1}, "position_complete must be bool"),
    ],
)
def test_malformed_trade_cells_fail_at_write_time(
    tmp_path: Path, row: dict[str, Any], message: str
) -> None:
    """A cell that cannot be typed is refused when the ledger is written.

    Args:
        tmp_path: Pytest temporary directory.
        row: Trade row with one malformed cell.
        message: Expected error fragment.
    """
    with pytest.raises(EpisodeLedgerError, match=message):
        write_episode_ledger(
            tmp_path / "bad",
            spec(n_sessions=1),
            equity=[100.0, 101.0],
            trades=[row],
        )


def test_numpy_boolean_completion_marker_is_normalized_at_write_time(tmp_path: Path) -> None:
    """Normalize NumPy boolean cells from pandas records into the typed ledger schema."""
    manifest_path = write_episode_ledger(
        tmp_path / "numpy-boolean",
        spec(n_sessions=1),
        equity=[100.0, 101.0],
        trades=[{"type": "close", "position_complete": np.bool_(True)}],
    )

    batches = list(open_episode_ledger(manifest_path.parent).iter_batches("trades"))

    assert len(batches) == 1
    assert batches[0].column("position_complete")[0].as_py() is True


def test_write_rejects_a_non_positive_chunk_size(tmp_path: Path) -> None:
    """A chunk size of zero is refused before anything is written.

    Args:
        tmp_path: Pytest temporary directory.
    """
    with pytest.raises(EpisodeLedgerError, match="chunk_rows"):
        write_episode_ledger(tmp_path / "bad", spec(), equity=[100.0], chunk_rows=0)
