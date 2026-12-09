"""Batches of independent recorded episodes: parity with the serial loop.

Each job owns its environment and its policy. A batch run with several workers
must return the same records and ledger identities as the serial run, in input
order. A job that fails must raise for the first failing job in input order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from decisioning.trade_setup import build_trade_setup_action_schema
from evaluation.ledger import EpisodeLedgerError, evaluate_episode_ledger, open_episode_ledger
from evaluation.rollout.decision_tape import RecordingActionFn, ReplayActionFn
from evaluation.rollout.ledger_episode import EpisodeJob, run_episode_batch
from evaluation.rollout.random_eligible_setup import RandomEligibleSetupPolicy
from tests.unit.evaluation.test_ledger_engine_rollout import FakeEnv, _winning_trade_log


def _equities(index: int) -> list[float]:
    """Return a distinct synthetic equity path for one job.

    Args:
        index: Job index.

    Returns:
        Equity values.
    """
    return [100.0, 100.0 + index, 99.0 + index / 2, 101.0 + index]


def _jobs(root: Path, count: int) -> list[EpisodeJob]:
    """Build independent jobs, each with its own environment and seeded policy.

    Args:
        root: Parent directory for the ledgers.
        count: Number of jobs.

    Returns:
        Jobs in index order.
    """
    schema = build_trade_setup_action_schema()
    jobs: list[EpisodeJob] = []
    for index in range(count):

        def make_env(index: int = index) -> Any:
            """Return a fresh environment for one job.

            Args:
                index: Job index.

            Returns:
                A synthetic environment.
            """
            return FakeEnv(_equities(index), trade_log=_winning_trade_log())

        policy = RandomEligibleSetupPolicy(schema, seed=index, trade_probability=0.5)
        jobs.append(
            EpisodeJob(
                make_env=make_env,
                action_fn=policy,
                directory=root / f"episode_{index}",
            )
        )
    return jobs


def test_batch_matches_serial_for_every_worker_count(tmp_path: Path) -> None:
    serial = run_episode_batch(_jobs(tmp_path / "serial", 5), workers=1)
    serial_identities = [e.record.ledger_identity for e in serial]

    for workers in (2, 4):
        parallel = run_episode_batch(_jobs(tmp_path / f"w{workers}", 5), workers=workers)
        assert [e.record for e in parallel] == [e.record for e in serial]
        assert [e.record.ledger_identity for e in parallel] == serial_identities


def test_batch_records_are_the_ledgers_on_disk(tmp_path: Path) -> None:
    episodes = run_episode_batch(_jobs(tmp_path, 3), workers=3)

    for episode in episodes:
        assert episode.record == evaluate_episode_ledger(episode.ledger_directory)
        assert episode.record.ledger_identity == (
            open_episode_ledger(episode.ledger_directory).identity
        )


def test_batch_keeps_input_order(tmp_path: Path) -> None:
    jobs = _jobs(tmp_path, 4)

    episodes = run_episode_batch(jobs, workers=4)

    assert [e.ledger_directory for e in episodes] == [job.directory for job in jobs]


def test_batch_of_replays_reproduces_the_recorded_batch(tmp_path: Path) -> None:
    jobs = _jobs(tmp_path / "record", 3)
    recorded = []
    for job in jobs:
        recorder = RecordingActionFn(job.action_fn)
        recorded.append(recorder)
    run_episode_batch(
        [
            EpisodeJob(job.make_env, recorder, job.directory)
            for job, recorder in zip(jobs, recorded, strict=True)
        ],
        workers=3,
    )
    replay_jobs = [
        EpisodeJob(
            make_env=job.make_env,
            action_fn=ReplayActionFn(recorder.tape()),
            directory=tmp_path / "replay" / f"episode_{index}",
        )
        for index, (job, recorder) in enumerate(zip(jobs, recorded, strict=True))
    ]

    replayed = run_episode_batch(replay_jobs, workers=2)

    original = [open_episode_ledger(job.directory).identity for job in jobs]
    assert [e.record.ledger_identity for e in replayed] == original


def test_empty_batch_returns_nothing() -> None:
    assert run_episode_batch([]) == ()


@pytest.mark.parametrize("workers", [0, 65, True, 1.5])
def test_batch_refuses_invalid_worker_counts(tmp_path: Path, workers: object) -> None:
    with pytest.raises(ValueError, match="workers"):
        run_episode_batch(_jobs(tmp_path, 1), workers=workers)  # type: ignore[arg-type]


def _occupied_jobs(root: Path) -> list[EpisodeJob]:
    """Build four jobs whose second and fourth ledger directories are already occupied.

    Args:
        root: Parent directory for the ledgers.

    Returns:
        Jobs in index order.
    """
    jobs = _jobs(root, 4)
    for index in (1, 3):
        jobs[index].directory.mkdir(parents=True)
        (jobs[index].directory / "occupied.txt").write_text("x", encoding="utf-8")
    return jobs


def test_batch_raises_the_first_failing_job_in_input_order(tmp_path: Path) -> None:
    with pytest.raises(EpisodeLedgerError, match="episode_1"):
        run_episode_batch(_occupied_jobs(tmp_path / "parallel"), workers=4)
    with pytest.raises(EpisodeLedgerError, match="episode_1"):
        run_episode_batch(_occupied_jobs(tmp_path / "serial"), workers=1)
