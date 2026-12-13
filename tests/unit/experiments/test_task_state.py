"""State machine, lease expiry and frozen-design guard for the persisted run state."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_graph import GIB, DagError, TaskGraph, TaskKind, TaskSpec
from experiments.runs.task_state import (
    AttemptRecord,
    AttemptStatus,
    FrozenDesignMismatchError,
    IllegalTransitionError,
    Lease,
    NodeState,
    RunDagState,
    ScientificOutcome,
    TaskStatus,
    load_run_state,
    save_run_state,
    transition,
)


def _graph(seed: int = 1) -> TaskGraph:
    """Build a two-node graph whose identity depends on ``seed``.

    Args:
        seed: Parameter that changes the frozen design.

    Returns:
        Two-node graph.
    """
    ingest = TaskSpec(
        "ingest",
        TaskKind.INGEST,
        ResourceRequest(cpus=1, memory_bytes=GIB),
        30,
        params={"seed": seed},
    )
    train = TaskSpec(
        "train",
        TaskKind.TRAIN,
        ResourceRequest(cpus=1, memory_bytes=GIB),
        30,
        depends_on=("ingest",),
        params={"seed": seed},
    )
    return TaskGraph([ingest, train])


def test_legal_transitions_pass_and_illegal_ones_raise() -> None:
    assert transition(TaskStatus.READY, TaskStatus.RUNNING) is TaskStatus.RUNNING
    assert transition(TaskStatus.RUNNING, TaskStatus.INTERRUPTED) is TaskStatus.INTERRUPTED
    with pytest.raises(IllegalTransitionError):
        transition(TaskStatus.SUCCEEDED, TaskStatus.READY)
    with pytest.raises(IllegalTransitionError):
        transition(TaskStatus.BLOCKED, TaskStatus.RUNNING)
    with pytest.raises(IllegalTransitionError):
        transition(TaskStatus.PENDING, TaskStatus.RUNNING)


def test_lease_expires_only_after_ttl_without_heartbeat() -> None:
    lease = Lease("owner", "a001", acquired_at=100.0, heartbeat_at=100.0, ttl_seconds=60.0)

    assert not lease.expired(160.0)
    assert lease.expired(161.0)
    assert not lease.renewed(161.0).expired(200.0)


def test_scientific_outcome_is_stored_apart_from_engineering_status() -> None:
    node = NodeState(
        status=TaskStatus.SUCCEEDED,
        attempts=(AttemptRecord("a001", AttemptStatus.SUCCEEDED, started_at=1.0, ended_at=2.0),),
        committed_attempt="a001",
        scientific_outcome=ScientificOutcome.BREACHED,
        outputs=("evaluation",),
    )

    assert node.status is TaskStatus.SUCCEEDED
    assert node.scientific_outcome is ScientificOutcome.BREACHED


def test_run_state_round_trips_and_refuses_another_frozen_graph(tmp_path: Path) -> None:
    graph = _graph(seed=1)
    state = RunDagState.initial(graph)
    key = graph.key_for("ingest")
    running = NodeState(
        status=TaskStatus.RUNNING,
        attempts=(AttemptRecord("a001", AttemptStatus.RUNNING, started_at=5.0),),
        lease=Lease("owner", "a001", 5.0, 5.0, 600.0),
    )
    state = RunDagState(state.graph_fingerprint, {**state.nodes, key: running})
    path = tmp_path / "run_state.json"

    save_run_state(path, state)

    assert load_run_state(path, graph) == state
    with pytest.raises(FrozenDesignMismatchError, match="different frozen task graph"):
        load_run_state(path, _graph(seed=2))


def test_missing_or_corrupt_run_state_is_explicit(tmp_path: Path) -> None:
    graph = _graph()
    path = tmp_path / "run_state.json"

    assert load_run_state(path, graph) is None

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DagError, match="unreadable"):
        load_run_state(path, graph)

    document = RunDagState.initial(graph).to_dict()
    del document["nodes"][graph.key_for("train")]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(FrozenDesignMismatchError, match="node set"):
        load_run_state(path, graph)


def test_every_scientific_outcome_maps_to_the_ledger_vocabulary_or_to_none() -> None:
    from typing import get_args

    from evaluation.ledger.record import OutcomeStatus
    from experiments.runs.task_state import ledger_outcome

    labels = set(get_args(OutcomeStatus))
    mapped = {outcome: ledger_outcome(outcome) for outcome in ScientificOutcome}

    assert mapped[ScientificOutcome.NOT_APPLICABLE] is None
    assert mapped[ScientificOutcome.COMPLETED] == "complete"
    assert mapped[ScientificOutcome.BREACHED] == "breached"
    assert all(label is None or label in labels for label in mapped.values())
