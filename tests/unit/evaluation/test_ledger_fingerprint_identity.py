"""Pinned ledger-scoped fingerprints: the shared canonical encoder must not change existing identities."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.ledger import ledger_logical_fingerprint, open_episode_ledger
from tests.unit.evaluation.ledger_engine_support import Fixture, lifecycle, snapshot, spec, write

PINNED_FINGERPRINT = "1a3201bcb5168bc0f1a7c2211fd984c9fe2a2254757e5761bba0fa362c015f55"
PINNED_CHANGED_FINGERPRINT = "607e5fed5278987f1b0c3a1d6143d76111116c49851cb8cfde507a1cab0b3b64"


def _episode(equity_last: float) -> Fixture:
    """Return the two-trade episode whose pinned fingerprints were recorded before the refactor.

    Args:
        equity_last: Final equity observation.

    Returns:
        The fixture.
    """
    equity = [100.0, 102.0, 101.0, equity_last]
    return Fixture(
        name="pinned",
        spec=spec(n_sessions=1),
        equity=equity,
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=4.0, net_pnl=4.0, complete=True),
        ],
        account_state=[snapshot(0, value, 100.0) for value in equity],
        breach_events=[],
    )


@pytest.mark.parametrize("chunk_rows", [1, 2, 1_000])
def test_fingerprint_of_the_pinned_episode_is_unchanged(tmp_path: Path, chunk_rows: int) -> None:
    directory = write(_episode(104.0), tmp_path, chunk_rows=chunk_rows)

    assert ledger_logical_fingerprint(open_episode_ledger(directory)) == PINNED_FINGERPRINT


def test_fingerprint_of_the_changed_episode_is_unchanged(tmp_path: Path) -> None:
    directory = write(_episode(104.5), tmp_path, chunk_rows=2)

    assert ledger_logical_fingerprint(open_episode_ledger(directory)) == PINNED_CHANGED_FINGERPRINT
