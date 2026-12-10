"""Batch evaluation of independent episode ledgers: parity with the serial loop.

Independent episodes may be evaluated concurrently. The batch must return the
serial records, in input order, for every worker count, and a corrupt ledger must
raise for the first failing ledger in input order whatever the scheduling.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from evaluation.ledger import (
    EpisodeLedgerError,
    evaluate_episode_ledger,
    evaluate_episode_ledgers,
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


def _episodes(root: Path) -> list[Path]:
    """Write five independent synthetic episodes covering every outcome class.

    Args:
        root: Parent directory for the ledgers.

    Returns:
        Ledger directories in a fixed order.
    """
    fixtures = [
        Fixture(
            name="complete",
            spec=spec(n_sessions=1),
            equity=[101.0, 104.0, 102.0, 108.0],
            trades=[
                lifecycle("p1", "open"),
                lifecycle("p1", "close", pnl=8.0, net_pnl=8.0, complete=True),
            ],
            account_state=[snapshot(0, 101.0, 100.0), snapshot(0, 108.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="breached",
            spec=spec(n_sessions=2, n_breach_sessions=1, breach_count=1),
            equity=[100.0, 97.0, 90.0],
            trades=[
                lifecycle("p1", "open"),
                lifecycle("p1", "stop_close", pnl=-10.0, net_pnl=-10.0, complete=True),
            ],
            breach_events=[{"session_id": 1}],
        ),
        Fixture(
            name="no_trade",
            spec=spec(n_sessions=1),
            equity=[100.0, 100.0, 100.0],
        ),
        Fixture(
            name="incomplete",
            spec=spec(n_sessions=1, completed=False),
            equity=[100.0, 103.0],
            trades=[lifecycle("p1", "open"), lifecycle("p1", "tp_partial_close", pnl=3.0)],
        ),
        Fixture(
            name="invalid",
            spec=spec(n_sessions=1),
            equity=[100.0, None, 101.0],
        ),
    ]
    return [write(fixture, root) for fixture in fixtures]


def test_batch_matches_serial_records_for_every_worker_count(tmp_path: Path) -> None:
    episodes = _episodes(tmp_path)
    serial = tuple(evaluate_episode_ledger(path) for path in episodes)

    assert evaluate_episode_ledgers(episodes) == serial
    for workers in (2, 3, 8):
        assert evaluate_episode_ledgers(episodes, workers=workers) == serial


def test_batch_preserves_input_order_under_permutation(tmp_path: Path) -> None:
    episodes = _episodes(tmp_path)
    reordered = list(reversed(episodes))

    forward = evaluate_episode_ledgers(episodes, workers=4)
    backward = evaluate_episode_ledgers(reordered, workers=4)

    assert backward == tuple(reversed(forward))


def test_batch_keeps_every_outcome_class(tmp_path: Path) -> None:
    records = evaluate_episode_ledgers(_episodes(tmp_path), workers=2)

    statuses = [record.status for record in records]
    assert statuses == ["complete", "breached", "no_trade", "incomplete", "invalid"]
    assert records[2].is_no_trade and records[2].metrics is not None
    assert records[4].metrics is None


def test_batch_of_nothing_is_empty() -> None:
    assert evaluate_episode_ledgers([]) == ()
    assert evaluate_episode_ledgers([], workers=4) == ()


@pytest.mark.parametrize("workers", [0, -1, 65, True, 2.0])
def test_batch_refuses_invalid_worker_counts(tmp_path: Path, workers: object) -> None:
    episodes = _episodes(tmp_path)[:1]

    with pytest.raises(ValueError, match="workers"):
        evaluate_episode_ledgers(episodes, workers=workers)  # type: ignore[arg-type]


def test_batch_raises_for_first_corrupt_ledger_in_input_order(tmp_path: Path) -> None:
    episodes = _episodes(tmp_path)
    missing_chunk = episodes[1] / "equity" / "part-00000.parquet"
    missing_chunk.unlink()
    tampered = episodes[3] / "equity" / "part-00000.parquet"
    tampered.write_bytes(b"not a parquet file")

    with pytest.raises(EpisodeLedgerError, match="chunk is missing"):
        evaluate_episode_ledgers(episodes, workers=4)
    with pytest.raises(EpisodeLedgerError, match="chunk is missing"):
        evaluate_episode_ledgers(episodes, workers=1)


def test_batch_reads_each_table_in_full(tmp_path: Path) -> None:
    episodes = _episodes(tmp_path)
    record = evaluate_episode_ledgers(episodes[:1], batch_rows=1)[0]
    reference = evaluate_episode_ledger(episodes[0], batch_rows=1_000)

    # Batch size changes only the rounding order of the streaming moments.
    assert record.status == reference.status
    assert record.reasons == reference.reasons
    assert record.ledger_identity == reference.ledger_identity
    assert record.metrics is not None and reference.metrics is not None
    for field in fields(record.metrics):
        assert same_value(
            getattr(record.metrics, field.name), getattr(reference.metrics, field.name)
        )
    assert set(record.ledger_rows) == set(LEDGER_TABLES)
