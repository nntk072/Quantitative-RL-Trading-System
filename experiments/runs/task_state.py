"""Task state machine, leases, attempt records and the controller-owned run state file.

Engineering status (where a task is in its lifecycle) and scientific outcome (what
the evaluated result means, such as breached or no-trade) are stored in separate
fields. A breached evaluation is a successful task with a scientific outcome, so
its dependents still run.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from artifacts.atomic import write_json_atomic
from experiments.runs.task_graph import DagError, TaskGraph


class TaskStatus(StrEnum):
    """Engineering lifecycle status of one task node."""

    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    BLOCKED = "blocked"


class ScientificOutcome(StrEnum):
    """Meaning of a completed task's result, separate from engineering status."""

    NOT_APPLICABLE = "not_applicable"
    COMPLETED = "completed"
    BREACHED = "breached"
    NO_TRADE = "no_trade"
    INCOMPLETE = "incomplete"


# Evaluation ledger outcome labels (evaluation.ledger.record.OutcomeStatus) for each scientific
# outcome. Not applicable has no evaluation record. Kept as literals so this module does not
# import the evaluation package; a test pins the labels to the ledger vocabulary.
_LEDGER_OUTCOME: dict[ScientificOutcome, str | None] = {
    ScientificOutcome.NOT_APPLICABLE: None,
    ScientificOutcome.COMPLETED: "complete",
    ScientificOutcome.BREACHED: "breached",
    ScientificOutcome.NO_TRADE: "no_trade",
    ScientificOutcome.INCOMPLETE: "incomplete",
}


def ledger_outcome(outcome: ScientificOutcome) -> str | None:
    """Return the evaluation ledger outcome label for a scientific outcome.

    Args:
        outcome: Scientific outcome recorded for a task.

    Returns:
        The ledger label, or None when the outcome has no evaluation record.
    """
    return _LEDGER_OUTCOME[outcome]


class AttemptStatus(StrEnum):
    """Status of one attempt of a task."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


TRANSITIONS: Mapping[TaskStatus, frozenset[TaskStatus]] = {
    # A verified commit may be adopted from any open state (cache hit, late commit
    # after an interruption, or a lost state file); conflicting commits fail the node.
    TaskStatus.PENDING: frozenset(
        {TaskStatus.READY, TaskStatus.BLOCKED, TaskStatus.SUCCEEDED, TaskStatus.FAILED}
    ),
    TaskStatus.READY: frozenset(
        {TaskStatus.RUNNING, TaskStatus.BLOCKED, TaskStatus.SUCCEEDED, TaskStatus.FAILED}
    ),
    TaskStatus.RUNNING: frozenset(
        {TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.INTERRUPTED}
    ),
    TaskStatus.INTERRUPTED: frozenset({TaskStatus.READY, TaskStatus.FAILED, TaskStatus.SUCCEEDED}),
    TaskStatus.SUCCEEDED: frozenset(),
    TaskStatus.FAILED: frozenset(),
    TaskStatus.BLOCKED: frozenset(),
}


class IllegalTransitionError(DagError):
    """A requested status change is not in the state machine."""


class FrozenDesignMismatchError(DagError):
    """Persisted run state belongs to a different graph than the one being resumed."""


def transition(current: TaskStatus, target: TaskStatus) -> TaskStatus:
    """Return ``target`` if the state machine allows the move from ``current``.

    Args:
        current: Status the node is in now.
        target: Status the controller wants to move to.

    Returns:
        The target status.

    Raises:
        IllegalTransitionError: If the move is not in the transition table.
    """
    if target not in TRANSITIONS[current]:
        raise IllegalTransitionError(f"illegal task transition {current.value} -> {target.value}")
    return target


@dataclass(frozen=True, slots=True)
class Lease:
    """Controller-owned claim on a running attempt, renewed while the attempt is observed alive.

    Attributes:
        owner: Identifier of the controller that holds the lease.
        attempt_id: Attempt the lease covers.
        acquired_at: Epoch seconds when the attempt was launched.
        heartbeat_at: Epoch seconds of the last observation that the attempt was alive.
        ttl_seconds: Seconds without an observation after which the lease has expired.
    """

    owner: str
    attempt_id: str
    acquired_at: float
    heartbeat_at: float
    ttl_seconds: float

    def expired(self, now: float) -> bool:
        """Report whether the lease has gone unrenewed for longer than its TTL.

        Args:
            now: Current epoch seconds.

        Returns:
            True when ``now`` is more than ``ttl_seconds`` after the last heartbeat.
        """
        return now - self.heartbeat_at > self.ttl_seconds

    def renewed(self, now: float) -> Lease:
        """Return a copy whose heartbeat is ``now``.

        Args:
            now: Current epoch seconds.

        Returns:
            Renewed lease.
        """
        return Lease(self.owner, self.attempt_id, self.acquired_at, now, self.ttl_seconds)


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Durable record of one attempt; the controller is the only writer.

    Attributes:
        attempt_id: Attempt directory name, unique within one task.
        status: Attempt status.
        started_at: Epoch seconds when the attempt was launched.
        ended_at: Epoch seconds when the attempt was resolved, if resolved.
        reason: Human-readable explanation for interruption or failure.
        manifest_sha256: Digest of the committed manifest, when committed.
    """

    attempt_id: str
    status: AttemptStatus
    started_at: float
    ended_at: float | None = None
    reason: str | None = None
    manifest_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class NodeState:
    """Engineering and scientific state of one task node.

    Attributes:
        status: Engineering status.
        attempts: Attempt history in launch order.
        lease: Lease of the running attempt, if any.
        committed_attempt: Attempt whose completion marker the controller accepted.
        scientific_outcome: Scientific meaning of the accepted result.
        outputs: Logical output names published by the accepted attempt.
        duplicate_attempts: Other attempts that committed identical results.
        reason: Why the node is blocked or failed, if it is.
    """

    status: TaskStatus = TaskStatus.PENDING
    attempts: tuple[AttemptRecord, ...] = ()
    lease: Lease | None = None
    committed_attempt: str | None = None
    scientific_outcome: ScientificOutcome = ScientificOutcome.NOT_APPLICABLE
    outputs: tuple[str, ...] = ()
    duplicate_attempts: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RunDagState:
    """Controller-owned snapshot of every node, bound to one frozen graph fingerprint.

    Attributes:
        graph_fingerprint: Fingerprint of the graph this state belongs to.
        nodes: Node state keyed by idempotency key.
    """

    graph_fingerprint: str
    nodes: Mapping[str, NodeState] = field(default_factory=dict)

    @classmethod
    def initial(cls, graph: TaskGraph) -> RunDagState:
        """Create the state of a graph that has not started.

        Args:
            graph: Validated task graph.

        Returns:
            State with every node pending.
        """
        return cls(graph.fingerprint, {key: NodeState() for key in graph.nodes})

    def to_dict(self) -> dict[str, Any]:
        """Serialize the state into strict JSON values.

        Returns:
            JSON-compatible mapping.
        """
        return {
            "schema_version": 1,
            "graph_fingerprint": self.graph_fingerprint,
            "nodes": {key: _node_to_dict(node) for key, node in sorted(self.nodes.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], graph: TaskGraph) -> RunDagState:
        """Restore state, refusing any file that does not match the graph it resumes.

        Args:
            data: Parsed JSON document written by ``to_dict``.
            graph: Graph the caller intends to resume.

        Returns:
            Restored state.

        Raises:
            FrozenDesignMismatchError: If the fingerprint or node set differs from the graph.
        """
        if data.get("schema_version") != 1:
            raise DagError("unsupported run state schema_version")
        if data.get("graph_fingerprint") != graph.fingerprint:
            raise FrozenDesignMismatchError(
                "persisted run state belongs to a different frozen task graph"
            )
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, dict) or set(raw_nodes) != set(graph.nodes):
            raise FrozenDesignMismatchError("persisted run state node set does not match the graph")
        return cls(
            data["graph_fingerprint"],
            {key: _node_from_dict(raw_nodes[key]) for key in graph.nodes},
        )


def _node_to_dict(node: NodeState) -> dict[str, Any]:
    """Serialize one node state.

    Args:
        node: Node state to serialize.

    Returns:
        JSON-compatible mapping.
    """
    return {
        "status": node.status.value,
        "attempts": [
            {
                "attempt_id": attempt.attempt_id,
                "status": attempt.status.value,
                "started_at": attempt.started_at,
                "ended_at": attempt.ended_at,
                "reason": attempt.reason,
                "manifest_sha256": attempt.manifest_sha256,
            }
            for attempt in node.attempts
        ],
        "lease": None
        if node.lease is None
        else {
            "owner": node.lease.owner,
            "attempt_id": node.lease.attempt_id,
            "acquired_at": node.lease.acquired_at,
            "heartbeat_at": node.lease.heartbeat_at,
            "ttl_seconds": node.lease.ttl_seconds,
        },
        "committed_attempt": node.committed_attempt,
        "scientific_outcome": node.scientific_outcome.value,
        "outputs": list(node.outputs),
        "duplicate_attempts": list(node.duplicate_attempts),
        "reason": node.reason,
    }


def _node_from_dict(data: Any) -> NodeState:
    """Restore one node state from its serialized mapping.

    Args:
        data: Parsed node mapping.

    Returns:
        Restored node state.
    """
    lease_data = data["lease"]
    return NodeState(
        status=TaskStatus(data["status"]),
        attempts=tuple(
            AttemptRecord(
                attempt_id=item["attempt_id"],
                status=AttemptStatus(item["status"]),
                started_at=float(item["started_at"]),
                ended_at=None if item["ended_at"] is None else float(item["ended_at"]),
                reason=item["reason"],
                manifest_sha256=item["manifest_sha256"],
            )
            for item in data["attempts"]
        ),
        lease=None
        if lease_data is None
        else Lease(
            owner=lease_data["owner"],
            attempt_id=lease_data["attempt_id"],
            acquired_at=float(lease_data["acquired_at"]),
            heartbeat_at=float(lease_data["heartbeat_at"]),
            ttl_seconds=float(lease_data["ttl_seconds"]),
        ),
        committed_attempt=data["committed_attempt"],
        scientific_outcome=ScientificOutcome(data["scientific_outcome"]),
        outputs=tuple(data["outputs"]),
        duplicate_attempts=tuple(data["duplicate_attempts"]),
        reason=data["reason"],
    )


def save_run_state(path: Path, state: RunDagState) -> None:
    """Atomically replace the run state file. Only the controller may call this.

    Args:
        path: Destination ``run_state.json``.
        state: State to persist.
    """
    write_json_atomic(path, state.to_dict(), default=None)


def load_run_state(path: Path, graph: TaskGraph) -> RunDagState | None:
    """Load persisted state for a graph, or return None when the run has not started.

    Args:
        path: Location of ``run_state.json``.
        graph: Graph the state must belong to.

    Returns:
        Restored state, or None if the file does not exist.

    Raises:
        FrozenDesignMismatchError: If the file belongs to another graph.
        DagError: If the file is not valid JSON in the expected shape.
    """
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DagError(f"run state is unreadable: {path}") from exc
    if not isinstance(data, dict):
        raise DagError(f"run state must be a JSON object: {path}")
    try:
        return RunDagState.from_dict(data, graph)
    except DagError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise DagError(f"run state has an invalid shape: {path}") from exc
