"""Run one episode, write it as a chunked v1 ledger, and evaluate the ledger.

This is the ledger counterpart of :func:`evaluation.rollout.episode_rollout.run_episode`.
Both read the same steps through :func:`collect_episode_steps`. The metric path
computes metrics directly. The ledger path first writes the equity path, the
lifecycle rows, the account snapshots, and the breach events to disk, then
evaluates the committed ledger. Recording an episode and re-evaluating it later
therefore give the same record.

The ledger carries no decision tape. Pair it with
:class:`evaluation.rollout.decision_tape.RecordingActionFn` to keep the decisions
that produced it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from evaluation.ledger import (
    EpisodeLedgerError,
    EpisodeLedgerSpec,
    EvaluationRecord,
    evaluate_episode_ledger,
    write_episode_ledger,
)
from evaluation.ledger.reader import DEFAULT_BATCH_ROWS
from evaluation.ledger.schema import DEFAULT_CHUNK_ROWS
from evaluation.ledger.v1_derive import derive_v1_tables
from evaluation.ledger.v1_store import write_v1_tables as write_v1_store
from evaluation.metrics.performance import DEFAULT_PERIODS_PER_YEAR

from .episode_rollout import EpisodeSteps, collect_episode_steps


@dataclass(frozen=True)
class RecordedEpisode:
    """A committed episode ledger and the record obtained by evaluating it.

    Attributes:
        ledger_directory: Directory of the committed ledger.
        record: Evaluation record of the committed ledger.
        v1_sidecar_written: Whether the schema v1 sidecar was written. False for a lifecycle-only
            trade log, which has no order events to derive order rows from.
    """

    ledger_directory: Path
    record: EvaluationRecord
    v1_sidecar_written: bool = False


def run_episode_to_ledger(
    env: Any,
    action_fn: Callable[[Any], Any],
    directory: str | Path,
    *,
    max_steps: int = 100_000,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    batch_rows: int = DEFAULT_BATCH_ROWS,
    write_v1_tables: bool = True,
    v1_daily_loss_limit: float | None = None,
) -> RecordedEpisode:
    """Run one episode, write its ledger, and evaluate the committed ledger.

    Args:
        env: Gym-style environment exposing ``reset()`` and ``step()``, and optionally
            ``initial_balance``, ``all_sessions``, ``trade_log`` and ``breach_events``.
        action_fn: Maps the observation to an action accepted by ``env``.
        directory: New or empty directory for the ledger.
        max_steps: Safety cap on the number of environment steps.
        periods_per_year: Bars per year used to annualise ratios.
        chunk_rows: Maximum rows per Parquet chunk.
        batch_rows: Maximum rows decoded per batch during evaluation.
        write_v1_tables: When true (the default), derive the schema v1 tables from the trade log and
            store them as a sidecar beside the ledger (see ``evaluation.ledger.v1_store``). v1 needs
            order events, so a trade log with none (lifecycle-only open and close rows) gets no
            sidecar, and ``RecordedEpisode.v1_sidecar_written`` is false. Order rows are never
            invented from lifecycle rows. A log that has order events but is inconsistent is refused.
        v1_daily_loss_limit: Daily-loss limit for the v1 risk rows. ``None`` derives no risk rows.

    Returns:
        The committed ledger directory and its evaluation record.

    Raises:
        EpisodeLedgerError: If the run-level fields cannot describe a valid episode, or
            the ledger cannot be written or read back.
    """
    steps = collect_episode_steps(env, action_fn, max_steps=max_steps)
    spec, breach_events = _episode_spec(env, steps, periods_per_year)
    trades = list(getattr(env, "trade_log", []))
    root = Path(directory)
    write_episode_ledger(
        root,
        spec,
        equity=list(steps.equities),
        trades=trades,
        account_state=steps.account_state_rows,
        breach_events=breach_events,
        chunk_rows=chunk_rows,
    )
    v1_written = False
    if write_v1_tables and any(event.get("type") == "order_submit" for event in trades):
        episode_tables = derive_v1_tables(
            trades,
            episode_id=root.name,
            account_rows=steps.account_state_rows,
            daily_loss_limit=v1_daily_loss_limit,
        )
        write_v1_store(root, episode_tables)
        v1_written = True
    record = evaluate_episode_ledger(root, batch_rows=batch_rows)
    return RecordedEpisode(ledger_directory=root, record=record, v1_sidecar_written=v1_written)


def _episode_spec(
    env: Any, steps: EpisodeSteps, periods_per_year: int
) -> tuple[EpisodeLedgerSpec, list[dict[str, Any]] | None]:
    """Derive the run-level fields and breach rows of one episode.

    The rules mirror :func:`run_episode`: the initial balance falls back to the first
    equity value, the breach count is the number of breach events, and the account
    trace counts as complete only when it has one snapshot per equity observation.

    Args:
        env: Environment that produced the steps.
        steps: Raw episode steps.
        periods_per_year: Annualisation basis.

    Returns:
        The episode spec and the breach rows, or ``None`` when the environment does not
        record breaches.

    Raises:
        EpisodeLedgerError: If the initial balance cannot be determined.
    """
    if hasattr(env, "initial_balance"):
        initial = float(env.initial_balance)
    elif steps.equities:
        initial = float(steps.equities[0])
    else:
        raise EpisodeLedgerError("episode has no equity and no initial balance")
    breach_events = (
        list(getattr(env, "breach_events", [])) if hasattr(env, "breach_events") else None
    )
    episode_equity = steps.last_info.get("episode_equity", {})
    completed = (
        episode_equity.get("completed_data_split") if isinstance(episode_equity, dict) else None
    )
    trace_complete = bool(steps.account_state_rows) and len(steps.account_state_rows) == len(
        steps.equities
    )
    spec = EpisodeLedgerSpec(
        initial_balance=initial,
        periods_per_year=periods_per_year,
        n_sessions=len(getattr(env, "all_sessions", [])),
        n_breach_sessions=None,
        breach_count=len(breach_events or []),
        completed_data_split=completed if isinstance(completed, bool) else None,
        account_state_trace_complete=trace_complete,
    )
    return spec, breach_events


MAX_EPISODE_WORKERS: Final = 64


@dataclass(frozen=True)
class EpisodeJob:
    """One independent episode to run and record.

    Each job builds its own environment and must own its policy. Jobs share no
    mutable state, so their results do not depend on the order or the number of
    workers that run them.

    Attributes:
        make_env: Factory that returns a fresh environment for this episode.
        action_fn: Policy or replay owned by this job alone.
        directory: New or empty ledger directory for this episode.
    """

    make_env: Callable[[], Any]
    action_fn: Callable[[Any], Any]
    directory: Path


def run_episode_batch(
    jobs: Sequence[EpisodeJob],
    *,
    workers: int = 1,
    max_steps: int = 100_000,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> tuple[RecordedEpisode, ...]:
    """Run independent episodes, each recorded as its own ledger, and return them in order.

    The batch never splits an episode and never shares an environment or a policy
    between jobs. With ``workers=k`` it returns the same records as the serial loop,
    in input order. If a job fails, the first failure in input order is raised.

    Args:
        jobs: Independent episode jobs.
        workers: Number of worker threads, between 1 and ``MAX_EPISODE_WORKERS``.
        max_steps: Safety cap on environment steps per episode.
        periods_per_year: Bars per year used to annualise ratios.
        chunk_rows: Maximum rows per Parquet chunk.

    Returns:
        One recorded episode per job, in input order.

    Raises:
        ValueError: If ``workers`` is outside its range.
    """
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError(f"workers must be between 1 and {MAX_EPISODE_WORKERS}")
    if not 1 <= workers <= MAX_EPISODE_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_EPISODE_WORKERS}")

    def run(job: EpisodeJob) -> RecordedEpisode:
        """Run one job with the batch settings.

        Args:
            job: Episode to run.

        Returns:
            The recorded episode.
        """
        return run_episode_to_ledger(
            job.make_env(),
            job.action_fn,
            job.directory,
            max_steps=max_steps,
            periods_per_year=periods_per_year,
            chunk_rows=chunk_rows,
        )

    if workers == 1 or len(jobs) <= 1:
        return tuple(run(job) for job in jobs)
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return tuple(pool.map(run, jobs))


__all__ = [
    "MAX_EPISODE_WORKERS",
    "EpisodeJob",
    "RecordedEpisode",
    "run_episode_batch",
    "run_episode_to_ledger",
]
