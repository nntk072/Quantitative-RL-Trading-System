"""Evaluate several independent episode ledgers as one batch.

Each ledger is an independent episode, so ledgers can be evaluated concurrently.
A batch never splits one ledger into pieces and never merges account state across
ledgers. Results are returned in input order, and a batch with ``workers=k`` gives
the same records as the serial loop, record for record. The native
BATCHED-ENVIRONMENT entry point is not needed for this: it generates episodes,
while this function only evaluates episodes that already exist on disk.

A corrupt ledger raises rather than being dropped. The error is raised for the
first failing ledger in input order, so the outcome does not depend on the
scheduling of the workers.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

from .engine import evaluate_episode_ledger
from .reader import DEFAULT_BATCH_ROWS
from .record import EvaluationRecord

MAX_EVALUATION_WORKERS: Final = 64


def evaluate_episode_ledgers(
    directories: Sequence[str | Path],
    *,
    workers: int = 1,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> tuple[EvaluationRecord, ...]:
    """Evaluate independent committed ledgers and return their records in input order.

    Args:
        directories: Committed episode ledger directories, one episode each.
        workers: Number of worker threads, between 1 and ``MAX_EVALUATION_WORKERS``.
        batch_rows: Maximum rows decoded per batch for each ledger.

    Returns:
        One record per directory, in the order given.

    Raises:
        ValueError: If ``workers`` is outside its range.
        EpisodeLedgerError: If any ledger fails validation; the first in input order wins.
    """
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= MAX_EVALUATION_WORKERS
    ):
        raise ValueError(f"workers must be between 1 and {MAX_EVALUATION_WORKERS}")
    paths = [Path(directory) for directory in directories]

    def evaluate(path: Path) -> EvaluationRecord:
        """Evaluate one ledger with the batch's row limit.

        Args:
            path: Committed ledger directory.

        Returns:
            The episode record.
        """
        return evaluate_episode_ledger(path, batch_rows=batch_rows)

    if workers == 1 or len(paths) <= 1:
        return tuple(evaluate(path) for path in paths)
    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        return tuple(pool.map(evaluate, paths))
