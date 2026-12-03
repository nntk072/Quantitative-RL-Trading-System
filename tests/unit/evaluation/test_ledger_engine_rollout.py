"""Rollouts that write a chunked v1 ledger: decision tapes, baselines, and replay.

The environment here is a synthetic gym-style fake that replays a fixed equity
path, so no market data or trained model is used. The tests check that a recorded
decision tape replays to the same ledger and record, that the always-no-trade and
random-eligible baselines write the expected decisions, and that the ledger path
agrees with the existing metric path on the same steps.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from decisioning.trade_setup import (
    NO_TRADE_ID,
    TRADE_SETUP_CATEGORY_COUNT,
    build_trade_setup_action_schema,
    trade_setup_id_from_box,
)
from evaluation.ledger import EpisodeLedgerError, EpisodeMetrics, open_episode_ledger
from evaluation.metrics.performance import PerformanceMetrics
from evaluation.rollout.decision_tape import DecisionTape, RecordingActionFn, ReplayActionFn
from evaluation.rollout.episode_rollout import run_episode
from evaluation.rollout.ledger_episode import run_episode_to_ledger
from evaluation.rollout.random_eligible_setup import AlwaysNoTradePolicy, RandomEligibleSetupPolicy
from tests.unit.evaluation.ledger_engine_support import lifecycle, same_value, snapshot

ELIGIBLE = (2, 7, 31)
SHARED_FIELDS = tuple(
    field.name
    for field in fields(EpisodeMetrics)
    if field.name in {f.name for f in fields(PerformanceMetrics)}
)


class FakeEnv:
    """Synthetic environment with a fixed equity path and fixed lifecycle rows.

    It records every action it receives, so a replay can be checked against the
    original decision sequence.
    """

    def __init__(
        self,
        equities: list[float],
        *,
        trade_log: list[dict[str, Any]] | None = None,
        breach_events: list[dict[str, Any]] | None = None,
        initial_balance: float | None = 100.0,
        sessions: int = 1,
        completed: bool = True,
        with_snapshots: bool = True,
    ) -> None:
        """Store the fixed episode.

        Args:
            equities: Equity reported on each step.
            trade_log: Lifecycle rows exposed as ``trade_log``.
            breach_events: Breach rows exposed as ``breach_events``; ``None`` hides the attribute.
            initial_balance: Balance exposed as ``initial_balance``; ``None`` hides it.
            sessions: Number of sessions in ``all_sessions``.
            completed: Declared split completion on the final step.
            with_snapshots: Whether each step reports an account snapshot.
        """
        self._equities = equities
        self._completed = completed
        self._with_snapshots = with_snapshots
        self._cursor = 0
        self.received: list[Any] = []
        self.trade_log = list(trade_log or [])
        self.all_sessions = list(range(sessions))
        if breach_events is not None:
            self.breach_events = list(breach_events)
        if initial_balance is not None:
            self.initial_balance = initial_balance

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restart the episode.

        Returns:
            Initial observation and an empty info mapping.
        """
        self._cursor = 0
        self.received = []
        return _observation(), {}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Advance one bar and report the fixed equity for it.

        Args:
            action: Action received from the policy; recorded, not used for dynamics.

        Returns:
            Observation, reward, terminated flag, truncated flag, and info.
        """
        self.received.append(action)
        equity = self._equities[self._cursor]
        self._cursor += 1
        done = self._cursor >= len(self._equities)
        info: dict[str, Any] = {"equity": equity}
        if self._with_snapshots:
            info["account_state_snapshot"] = snapshot(0, equity, self._equities[0])
        if done:
            info["episode_equity"] = {"completed_data_split": self._completed}
        return _observation(), 0.0, done, False, info


def _observation() -> dict[str, Any]:
    """Return a synthetic observation with a fixed eligible setup mask.

    Returns:
        Observation mapping with ``trade_setup_mask``.
    """
    mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
    mask[NO_TRADE_ID] = 1.0
    mask[list(ELIGIBLE)] = 1.0
    return {"trade_setup_mask": mask}


def _winning_trade_log() -> list[dict[str, Any]]:
    """Return one completed winning position.

    Returns:
        Lifecycle rows.
    """
    return [
        lifecycle("p1", "open"),
        lifecycle("p1", "close", pnl=6.0, net_pnl=6.0, complete=True),
    ]


def test_recorded_tape_replays_to_identical_ledger_and_record(tmp_path: Path) -> None:
    schema = build_trade_setup_action_schema()
    recorder = RecordingActionFn(RandomEligibleSetupPolicy(schema, seed=7, trade_probability=0.6))
    first_env = FakeEnv([100.0, 101.0, 99.0, 104.0], trade_log=_winning_trade_log())

    first = run_episode_to_ledger(first_env, recorder, tmp_path / "first")
    tape = recorder.tape()
    replay_env = FakeEnv([100.0, 101.0, 99.0, 104.0], trade_log=_winning_trade_log())
    second = run_episode_to_ledger(replay_env, ReplayActionFn(tape), tmp_path / "second")

    assert len(tape) == 4
    assert second.record == first.record
    assert open_episode_ledger(second.ledger_directory).identity == (
        open_episode_ledger(first.ledger_directory).identity
    )
    assert len(replay_env.received) == len(first_env.received) == 4
    for original, replayed in zip(first_env.received, replay_env.received, strict=True):
        np.testing.assert_array_equal(original, replayed)


def test_tape_digest_round_trips_through_replay_and_detects_change(tmp_path: Path) -> None:
    schema = build_trade_setup_action_schema()
    recorder = RecordingActionFn(RandomEligibleSetupPolicy(schema, seed=3, trade_probability=1.0))
    run_episode_to_ledger(
        FakeEnv([100.0, 100.5, 101.0], trade_log=_winning_trade_log()),
        recorder,
        tmp_path / "recorded",
    )
    tape = recorder.tape()
    replay = ReplayActionFn(tape)
    rerecorded = RecordingActionFn(replay)
    for _ in range(len(tape)):
        rerecorded(_observation())
    assert rerecorded.tape().digest() == tape.digest()
    assert replay.remaining == 0

    altered_rows = list(tape.rows)
    altered_rows[0] = tuple(v + 1.0 for v in altered_rows[0])
    altered = DecisionTape(kind=tape.kind, rows=tuple(altered_rows))
    assert altered.digest() != tape.digest()


def test_always_no_trade_baseline_writes_a_no_trade_ledger(tmp_path: Path) -> None:
    schema = build_trade_setup_action_schema()
    recorder = RecordingActionFn(AlwaysNoTradePolicy(schema))
    env = FakeEnv([100.0, 100.0, 100.0], trade_log=[])

    episode = run_episode_to_ledger(env, recorder, tmp_path / "no_trade")

    assert episode.record.status == "no_trade"
    assert episode.record.is_no_trade is True
    assert episode.record.metrics is not None
    assert episode.record.metrics.n_trades == 0
    setups = [trade_setup_id_from_box(float(row[0])) for row in recorder.tape().rows]
    assert setups == [NO_TRADE_ID] * 3


def test_random_eligible_baseline_only_selects_eligible_setups(tmp_path: Path) -> None:
    schema = build_trade_setup_action_schema()
    recorder = RecordingActionFn(RandomEligibleSetupPolicy(schema, seed=11, trade_probability=1.0))
    run_episode_to_ledger(FakeEnv([100.0] * 12), recorder, tmp_path / "random")

    setups = {trade_setup_id_from_box(float(row[0])) for row in recorder.tape().rows}
    assert setups <= set(ELIGIBLE)
    assert setups


def test_ledger_path_agrees_with_metric_path_on_the_same_steps(tmp_path: Path) -> None:
    equities = [100.0, 103.0, 101.0, 108.0]
    action_schema = build_trade_setup_action_schema()
    policy = RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5)
    metric_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    metrics = run_episode(metric_env, RecordingActionFn(policy))

    ledger_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    episode = run_episode_to_ledger(
        ledger_env,
        RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5),
        tmp_path / "agree",
    )

    assert episode.record.metrics is not None
    for name in SHARED_FIELDS:
        assert same_value(getattr(episode.record.metrics, name), getattr(metrics, name)), name


def test_invalid_equity_is_recorded_as_invalid_not_raised(tmp_path: Path) -> None:
    env = FakeEnv([100.0, float("nan"), 101.0], trade_log=_winning_trade_log())

    episode = run_episode_to_ledger(env, lambda _obs: 0, tmp_path / "invalid")

    assert episode.record.status == "invalid"
    assert episode.record.is_invalid is True
    assert episode.record.metrics is None
    assert episode.record.reasons == ("equity_missing_or_nonfinite",)


def test_episode_without_steps_or_initial_balance_is_refused(tmp_path: Path) -> None:
    env = FakeEnv([100.0], initial_balance=None)

    with pytest.raises(EpisodeLedgerError, match="no equity and no initial balance"):
        run_episode_to_ledger(env, lambda _obs: 0, tmp_path / "empty", max_steps=0)


def test_episode_without_steps_records_an_invalid_ledger(tmp_path: Path) -> None:
    env = FakeEnv([100.0], initial_balance=100.0)

    episode = run_episode_to_ledger(env, lambda _obs: 0, tmp_path / "empty_invalid", max_steps=0)

    assert episode.record.status == "invalid"
    assert episode.record.reasons == ("no_equity_observations",)


def test_recorder_keeps_action_kind_and_restores_it_on_replay() -> None:
    recorder = RecordingActionFn(lambda _obs: 2)
    assert recorder({}) == 2
    recorder_vector = RecordingActionFn(lambda _obs: np.array([0.5, -1.0], dtype=np.float32))
    recorder_vector({})
    tape = recorder_vector.tape()

    replayed = ReplayActionFn(tape)({})

    assert tape.kind == "vector"
    assert replayed.dtype == np.float32
    np.testing.assert_array_equal(replayed, np.array([0.5, -1.0], dtype=np.float32))
    int_tape = RecordingActionFn(lambda _obs: 2)
    int_tape({})
    assert ReplayActionFn(int_tape.tape())({}) == 2
    assert isinstance(ReplayActionFn(int_tape.tape())({}), int)


def test_replay_refuses_to_run_past_its_tape() -> None:
    replay = ReplayActionFn(DecisionTape(kind="int", rows=((1.0,),)))
    replay({})

    with pytest.raises(ValueError, match="exhausted"):
        replay({})


def test_recorder_refuses_mixed_kinds_widths_and_non_finite_actions() -> None:
    mixed = iter([1, 0.5])
    recorder = RecordingActionFn(lambda _obs: next(mixed))
    recorder({})
    with pytest.raises(ValueError, match="kind changed"):
        recorder({})

    widths = iter([np.zeros(2), np.zeros(3)])
    vector = RecordingActionFn(lambda _obs: next(widths))
    vector({})
    with pytest.raises(ValueError, match="one width"):
        vector({})

    nonfinite = RecordingActionFn(lambda _obs: float("inf"))
    with pytest.raises(ValueError, match="finite"):
        nonfinite({})

    boolean = RecordingActionFn(lambda _obs: True)
    with pytest.raises(ValueError, match="boolean"):
        boolean({})


@pytest.mark.parametrize(
    ("kind", "rows", "message"),
    [
        ("int", ((1.5,),), "exact integers"),
        ("int", ((float("nan"),),), "finite"),
        ("float", ((1.0, 2.0),), "exactly one value"),
        ("vector", ((1.0,), (1.0, 2.0)), "share one width"),
        ("other", ((1.0,),), "unknown"),
    ],
)
def test_decision_tape_validates_its_contents(
    kind: str, rows: tuple[tuple[float, ...], ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DecisionTape(kind=kind, rows=rows)  # type: ignore[arg-type]


def test_empty_tape_has_a_stable_digest_and_no_decisions() -> None:
    empty = RecordingActionFn(lambda _obs: 0).tape()

    assert len(empty) == 0
    assert empty.kind == "float"
    assert empty.digest() == DecisionTape(kind="float", rows=()).digest()
