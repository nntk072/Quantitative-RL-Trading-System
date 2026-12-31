"""Single-writer controller for the experiment task graph.

The controller is the only writer of ``run_state.json``. Each step reconciles
the recorded state with what workers committed on disk, applies the retry policy,
propagates dependency failures and dispatches ready tasks within the allocation
capacity. Launching goes through a ``Launcher`` seam, so the same logic runs
against a fake launcher in tests and against the existing Slurm worker dispatch in
production. ``resolve_plan`` and the ``resolve`` command describe the schedule
without launching anything.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import IO, Any, Protocol

import yaml

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_commit import AttemptCommit, AttemptVerdict, verify_attempt
from experiments.runs.task_graph import (
    GIB,
    DagError,
    TaskGraph,
    TaskNode,
    task_graph_from_mapping,
)
from experiments.runs.task_state import (
    AttemptRecord,
    AttemptStatus,
    Lease,
    NodeState,
    RunDagState,
    TaskStatus,
    load_run_state,
    save_run_state,
    transition,
)

RUN_STATE_FILE = "run_state.json"
ATTEMPTS_DIR = "attempts"
LOCK_FILE = "controller.lock"
DEFAULT_LEASE_TTL_SECONDS = 600.0
_BLOCKING_STATUSES = frozenset({TaskStatus.FAILED, TaskStatus.BLOCKED})


class ProbeState(StrEnum):
    """What the launcher can say about a live attempt."""

    RUNNING = "running"
    EXITED = "exited"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class AttemptSpec:
    """Identity and location of one attempt, handed to the launcher.

    Attributes:
        task_key: Idempotency key of the node.
        task_id: Declared identifier of the node's first alias.
        attempt_id: Attempt directory name.
        attempt_number: One-based attempt count for this node.
        attempt_dir: Directory the worker must publish into.
    """

    task_key: str
    task_id: str
    attempt_id: str
    attempt_number: int
    attempt_dir: Path


class Launcher(Protocol):
    """Seam between the controller and the process that runs an attempt."""

    def launch(self, attempt: AttemptSpec, node: TaskNode) -> None:
        """Start one attempt. The attempt must publish only inside ``attempt.attempt_dir``.

        Args:
            attempt: Identity and output location of the attempt.
            node: Resolved node with its resource request.
        """

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Report whether the attempt process is still running.

        Args:
            attempt: Attempt to observe.

        Returns:
            Observed state; ``UNKNOWN`` when the launcher cannot tell.
        """


@dataclass(frozen=True, slots=True)
class StepReport:
    """Events from one controller step, keyed by each node's first task identifier."""

    launched: tuple[str, ...] = ()
    succeeded: tuple[str, ...] = ()
    interrupted: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    waiting: tuple[str, ...] = ()


@dataclass(slots=True)
class _Events:
    """Mutable accumulator for one step."""

    launched: list[str] = field(default_factory=list)
    succeeded: list[str] = field(default_factory=list)
    interrupted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)

    def report(self) -> StepReport:
        """Freeze the accumulated events.

        Returns:
            Immutable step report.
        """
        return StepReport(
            tuple(self.launched),
            tuple(self.succeeded),
            tuple(self.interrupted),
            tuple(self.failed),
            tuple(self.blocked),
            tuple(self.waiting),
        )


def _amounts(request: ResourceRequest) -> tuple[int, int, int, int, int]:
    """Flatten a resource request into comparable integer amounts.

    Args:
        request: Resource request or capacity.

    Returns:
        CPUs, memory bytes, GPUs, GPU memory bytes and scratch bytes.
    """
    return (
        request.cpus,
        request.memory_bytes,
        request.gpus,
        request.gpu_memory_bytes,
        request.scratch_bytes,
    )


def _fits(request: ResourceRequest, remaining: Sequence[int]) -> bool:
    """Report whether every amount in the request is within what remains.

    Args:
        request: Resource request to admit.
        remaining: Amounts still unreserved, in ``_amounts`` order.

    Returns:
        True when the request fits.
    """
    return all(needed <= left for needed, left in zip(_amounts(request), remaining, strict=True))


def _check_capacity(graph: TaskGraph, capacity: ResourceRequest) -> None:
    """Refuse any task whose request exceeds the allocation, including GPUs on a CPU-only node.

    Args:
        graph: Validated graph.
        capacity: Total resources of the allocation.

    Raises:
        DagError: If a task cannot ever fit.
    """
    for node in graph.nodes.values():
        if not _fits(node.spec.resources, _amounts(capacity)):
            raise DagError(
                f"task {node.spec.task_id} requests more resources than the allocation provides"
            )


def _subtract(remaining: Sequence[int], request: ResourceRequest) -> list[int]:
    """Reserve a request from the remaining amounts.

    Args:
        remaining: Amounts still unreserved.
        request: Request being reserved.

    Returns:
        New remaining amounts.
    """
    return [left - needed for left, needed in zip(remaining, _amounts(request), strict=True)]


class TaskController:
    """Reconcile, retry and dispatch the task graph; the sole writer of its run state."""

    def __init__(
        self,
        graph: TaskGraph,
        root: Path,
        launcher: Launcher,
        *,
        capacity: ResourceRequest,
        clock: Callable[[], float] = time.time,
        lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        owner: str | None = None,
        deadline: float | None = None,
    ) -> None:
        """Bind the graph to a run directory and an allocation.

        Args:
            graph: Validated graph; its fingerprint freezes the design.
            root: Run directory holding the state file, lock and attempt directories.
            launcher: Process seam used to start and observe attempts.
            capacity: Total resources the controller may reserve.
            clock: Epoch-seconds source, injectable for tests.
            lease_ttl_seconds: Seconds without an observation before a lease expires.
            owner: Controller identifier recorded in leases.
            deadline: Epoch seconds by which work must finish. A task is started only when
                its expected wall time fits before this point; None disables the budget.

        Raises:
            DagError: If a task exceeds the capacity or the TTL is not positive.
        """
        if lease_ttl_seconds <= 0:
            raise DagError("lease TTL must be positive")
        _check_capacity(graph, capacity)
        self._graph = graph
        self._root = root
        self._launcher = launcher
        self._capacity = capacity
        self._clock = clock
        self._ttl = lease_ttl_seconds
        self._owner = owner or f"controller-{uuid.uuid4().hex[:12]}"
        self._deadline = deadline
        self._state: RunDagState | None = None
        self._lock: IO[str] | None = None

    @property
    def state_path(self) -> Path:
        """Return the run state file path.

        Returns:
            Path of ``run_state.json`` under the run directory.
        """
        return self._root / RUN_STATE_FILE

    @property
    def state(self) -> RunDagState:
        """Return the loaded run state.

        Returns:
            Node states keyed by idempotency key.

        Raises:
            DagError: If ``load`` has not been called.
        """
        if self._state is None:
            raise DagError("controller state is not loaded")
        return self._state

    def attempt_dir(self, task_key: str, attempt_id: str) -> Path:
        """Return the directory where one attempt publishes.

        Args:
            task_key: Idempotency key of the node.
            attempt_id: Attempt identifier.

        Returns:
            Attempt directory path.
        """
        return self._root / ATTEMPTS_DIR / task_key / attempt_id

    def __enter__(self) -> TaskController:
        """Acquire the controller lock and load state.

        Returns:
            This controller.
        """
        self.load()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release the controller lock.

        Args:
            *_exc: Exception information from the with block, unused.
        """
        self.close()

    def load(self) -> RunDagState:
        """Take the single-controller lock and load or initialize run state.

        Returns:
            Loaded state.

        Raises:
            DagError: If another controller holds the run or the state belongs to
                another frozen graph.
        """
        from artifacts.atomic import lock_file_handle

        self._root.mkdir(parents=True, exist_ok=True)
        handle = (self._root / LOCK_FILE).open("a+", encoding="utf-8")
        try:
            lock_file_handle(handle, non_blocking=True)
        except BlockingIOError:
            handle.close()
            raise DagError(f"another controller holds the run at {self._root}") from None
        self._lock = handle
        self._state = load_run_state(self.state_path, self._graph) or RunDagState.initial(
            self._graph
        )
        return self._state

    def close(self) -> None:
        """Release the controller lock. The state file is already durable."""
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def step(self) -> StepReport:
        """Reconcile, propagate, dispatch, then return what changed.

        Returns:
            Events from this step.
        """
        if self._state is None:
            self.load()
        now = self._clock()
        events = _Events()
        for key in self._graph.nodes:
            self._reconcile(key, now, events)
        self._propagate(events)
        self._dispatch(now, events)
        return events.report()

    def _node(self, key: str) -> NodeState:
        """Return the current state of a node.

        Args:
            key: Idempotency key.

        Returns:
            Node state.
        """
        return self.state.nodes[key]

    def _set_node(self, key: str, node: NodeState) -> None:
        """Replace one node and persist the whole state before returning.

        Args:
            key: Idempotency key.
            node: New node state.
        """
        nodes = dict(self.state.nodes)
        nodes[key] = node
        self._state = RunDagState(self.state.graph_fingerprint, nodes)
        save_run_state(self.state_path, self._state)

    def _task_id(self, key: str) -> str:
        """Return the first declared identifier of a node for reporting.

        Args:
            key: Idempotency key.

        Returns:
            Task identifier.
        """
        return self._graph.nodes[key].spec.task_id

    def _spec(self, key: str, attempt: AttemptRecord, number: int) -> AttemptSpec:
        """Build the launcher-facing identity of an attempt.

        Args:
            key: Idempotency key.
            attempt: Attempt record.
            number: One-based attempt count.

        Returns:
            Attempt specification.
        """
        return AttemptSpec(
            task_key=key,
            task_id=self._task_id(key),
            attempt_id=attempt.attempt_id,
            attempt_number=number,
            attempt_dir=self.attempt_dir(key, attempt.attempt_id),
        )

    def _attempt_verdicts(self, key: str) -> dict[str, AttemptCommit]:
        """Verify every attempt directory recorded on disk for one node.

        Args:
            key: Idempotency key.

        Returns:
            Verdict per attempt identifier, in sorted order.
        """
        base = self._root / ATTEMPTS_DIR / key
        if not base.is_dir():
            return {}
        return {
            path.name: verify_attempt(path, task_key=key, attempt_id=path.name)
            for path in sorted(base.iterdir())
            if path.is_dir()
        }

    def _reconcile(self, key: str, now: float, events: _Events) -> None:
        """Bring one node's recorded state in line with the attempts on disk.

        Args:
            key: Idempotency key.
            now: Epoch seconds for this step.
            events: Step accumulator.
        """
        node = self._node(key)
        if node.status in (TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.BLOCKED):
            return
        probe = ProbeState.UNKNOWN
        running = node.attempts[-1] if node.status is TaskStatus.RUNNING and node.attempts else None
        if running is not None:
            probe = self._launcher.probe(self._spec(key, running, len(node.attempts)))
        verdicts = self._attempt_verdicts(key)
        committed = [
            (attempt_id, v)
            for attempt_id, v in verdicts.items()
            if v.verdict is AttemptVerdict.COMMITTED
        ]
        if committed:
            digests = {verdict.result_sha256 for _, verdict in committed}
            if len(digests) > 1:
                self._fail(
                    key, "conflicting completions: " + ", ".join(sorted(verdicts)), now, events
                )
                return
            first_id, first = committed[0]
            duplicates = tuple(attempt_id for attempt_id, _ in committed[1:])
            self._succeed(key, first_id, first, duplicates, now, events)
            return
        if running is None:
            if node.status is TaskStatus.INTERRUPTED:
                self._retry_or_fail(key, events)
            return
        verdict = verdicts.get(running.attempt_id)
        if verdict is not None and verdict.verdict is AttemptVerdict.FAILED:
            self._fail(key, f"attempt {running.attempt_id} failed: {verdict.reason}", now, events)
            return
        if probe is ProbeState.RUNNING:
            self._set_node(key, replace(node, lease=self._renewed(node, now)))
            return
        reason = verdict.reason if verdict is not None else "no completion marker"
        if probe is ProbeState.EXITED:
            self._interrupt(key, f"process exited without a commit: {reason}", now, events)
            return
        if node.lease is None or node.lease.expired(now):
            self._interrupt(
                key, f"no live process observed and lease expired: {reason}", now, events
            )

    def _renewed(self, node: NodeState, now: float) -> Lease:
        """Renew a node's lease from an observation at ``now``.

        Args:
            node: Node whose attempt is observed alive.
            now: Observation time.

        Returns:
            Renewed lease.

        Raises:
            DagError: If the running node has no lease.
        """
        if node.lease is None:
            raise DagError("running task has no lease")
        return node.lease.renewed(now)

    @staticmethod
    def _ended(
        node: NodeState,
        attempt_id: str,
        *,
        status: AttemptStatus,
        now: float,
        reason: str | None = None,
        manifest_sha256: str | None = None,
    ) -> tuple[AttemptRecord, ...]:
        """Return the attempt history with one attempt resolved.

        Args:
            node: Node whose history changes.
            attempt_id: Attempt being resolved.
            status: Terminal attempt status.
            now: Epoch seconds when it was resolved.
            reason: Explanation for interruption or failure.
            manifest_sha256: Digest of the committed manifest, when committed.

        Returns:
            Updated attempt history, with the record in its original position.
        """
        started = now
        for record in node.attempts:
            if record.attempt_id == attempt_id:
                started = record.started_at
        resolved = AttemptRecord(
            attempt_id,
            status,
            started_at=started,
            ended_at=now,
            reason=reason,
            manifest_sha256=manifest_sha256,
        )
        history = [record for record in node.attempts if record.attempt_id != attempt_id]
        index = next(
            (i for i, record in enumerate(node.attempts) if record.attempt_id == attempt_id),
            len(history),
        )
        history.insert(index, resolved)
        return tuple(history)

    def _succeed(
        self,
        key: str,
        attempt_id: str,
        verdict: AttemptCommit,
        duplicates: tuple[str, ...],
        now: float,
        events: _Events,
    ) -> None:
        """Accept a verified completion and record its scientific outcome separately.

        Args:
            key: Idempotency key.
            attempt_id: Accepted attempt.
            verdict: Its verified commit.
            duplicates: Other attempts that committed identical results.
            now: Epoch seconds for this step.
            events: Step accumulator.
        """
        node = self._node(key)
        target = transition(node.status, TaskStatus.SUCCEEDED)
        history = self._ended(
            node,
            attempt_id,
            status=AttemptStatus.SUCCEEDED,
            now=now,
            manifest_sha256=verdict.manifest_sha256,
        )
        for record in node.attempts:
            if record.status is AttemptStatus.RUNNING and record.attempt_id != attempt_id:
                history = self._ended(
                    replace(node, attempts=history),
                    record.attempt_id,
                    status=AttemptStatus.INTERRUPTED,
                    now=now,
                    reason=f"superseded by committed attempt {attempt_id}",
                )
        self._set_node(
            key,
            NodeState(
                status=target,
                attempts=history,
                lease=None,
                committed_attempt=attempt_id,
                scientific_outcome=verdict.outcome,
                outputs=verdict.outputs,
                duplicate_attempts=duplicates,
                reason=None,
            ),
        )
        events.succeeded.append(self._task_id(key))

    def _fail(self, key: str, reason: str, now: float, events: _Events) -> None:
        """Mark a node failed with no further retry.

        Args:
            key: Idempotency key.
            reason: Why the node failed.
            now: Epoch seconds for this step.
            events: Step accumulator.
        """
        node = self._node(key)
        target = transition(node.status, TaskStatus.FAILED)
        history = node.attempts
        if node.status is TaskStatus.RUNNING and node.attempts:
            history = self._ended(
                node,
                node.attempts[-1].attempt_id,
                status=AttemptStatus.FAILED,
                now=now,
                reason=reason,
            )
        self._set_node(
            key, replace(node, status=target, attempts=history, lease=None, reason=reason)
        )
        events.failed.append(self._task_id(key))

    def _interrupt(self, key: str, reason: str, now: float, events: _Events) -> None:
        """Record an interrupted attempt, then apply the retry policy at once.

        Args:
            key: Idempotency key.
            reason: Why the attempt was interrupted.
            now: Epoch seconds for this step.
            events: Step accumulator.
        """
        node = self._node(key)
        attempt_id = node.attempts[-1].attempt_id
        history = self._ended(
            node,
            attempt_id,
            status=AttemptStatus.INTERRUPTED,
            now=now,
            reason=reason,
        )
        interrupted = replace(
            node,
            status=transition(node.status, TaskStatus.INTERRUPTED),
            attempts=history,
            lease=None,
            reason=reason,
        )
        self._set_node(key, interrupted)
        events.interrupted.append(self._task_id(key))
        self._retry_or_fail(key, events)

    def _retry_or_fail(self, key: str, events: _Events) -> None:
        """Make an interrupted node ready again while its attempt budget remains.

        Args:
            key: Idempotency key.
            events: Step accumulator.
        """
        node = self._node(key)
        spec = self._graph.nodes[key].spec
        used = len(node.attempts)
        if used < spec.retry.max_attempts:
            self._set_node(key, replace(node, status=transition(node.status, TaskStatus.READY)))
            return
        reason = f"retry budget exhausted after {used} attempt(s): {node.reason}"
        self._set_node(
            key,
            replace(
                node,
                status=transition(node.status, TaskStatus.FAILED),
                reason=reason,
            ),
        )
        events.failed.append(self._task_id(key))

    def _block(self, key: str, reason: str, events: _Events) -> None:
        """Block a node whose inputs cannot be satisfied.

        Args:
            key: Idempotency key.
            reason: Why it is blocked.
            events: Step accumulator.
        """
        node = self._node(key)
        self._set_node(
            key, replace(node, status=transition(node.status, TaskStatus.BLOCKED), reason=reason)
        )
        events.blocked.append(self._task_id(key))

    def _propagate(self, events: _Events) -> None:
        """Block dependents of failures and mark satisfied pending nodes ready.

        A dependency that succeeded with a breached or no-trade outcome still
        satisfies its dependents; only engineering failure or blocking blocks them.

        Args:
            events: Step accumulator.
        """
        for key, graph_node in self._graph.nodes.items():
            node = self._node(key)
            if node.status not in (TaskStatus.PENDING, TaskStatus.READY):
                continue
            dependencies = [(dep, self._node(dep)) for dep in graph_node.dependencies]
            blocking = [
                (dep, dep_state)
                for dep, dep_state in dependencies
                if dep_state.status in _BLOCKING_STATUSES
            ]
            if blocking:
                dep, dep_state = blocking[0]
                self._block(
                    key,
                    f"dependency {self._task_id(dep)} is {dep_state.status.value}",
                    events,
                )
                continue
            if any(dep_state.status is not TaskStatus.SUCCEEDED for _, dep_state in dependencies):
                continue
            available = {name for _, dep_state in dependencies for name in dep_state.outputs}
            missing = sorted(set(graph_node.spec.required_inputs) - available)
            if missing:
                self._block(key, "missing required input(s): " + ", ".join(missing), events)
                continue
            if node.status is TaskStatus.PENDING:
                self._set_node(key, replace(node, status=transition(node.status, TaskStatus.READY)))

    def _dispatch(self, now: float, events: _Events) -> None:
        """Launch ready nodes in topological order while capacity remains.

        Args:
            now: Epoch seconds for this step.
            events: Step accumulator.
        """
        remaining = list(_amounts(self._capacity))
        for key, graph_node in self._graph.nodes.items():
            if self._node(key).status is TaskStatus.RUNNING:
                remaining = _subtract(remaining, graph_node.spec.resources)
        for key, graph_node in self._graph.nodes.items():
            node = self._node(key)
            if node.status is not TaskStatus.READY:
                continue
            request = graph_node.spec.resources
            fits_budget = self._deadline is None or (
                now + graph_node.spec.expected_wall_seconds <= self._deadline
            )
            if not fits_budget or not _fits(request, remaining):
                events.waiting.append(self._task_id(key))
                continue
            remaining = _subtract(remaining, request)
            number = len(node.attempts) + 1
            attempt_id = f"a{number:03d}"
            self.attempt_dir(key, attempt_id).mkdir(parents=True, exist_ok=True)
            record = AttemptRecord(attempt_id, AttemptStatus.RUNNING, started_at=now)
            running = replace(
                node,
                status=transition(node.status, TaskStatus.RUNNING),
                attempts=(*node.attempts, record),
                lease=Lease(self._owner, attempt_id, now, now, self._ttl),
                reason=None,
            )
            self._set_node(key, running)
            try:
                self._launcher.launch(self._spec(key, record, number), graph_node)
            except OSError as exc:
                # Transient I/O (scheduler unreachable, storage timeout): the retry budget decides.
                self._interrupt(key, f"launch failed (transient I/O): {exc}", now, events)
                continue
            except Exception as exc:
                # Any other refusal is a defect in the request and would fail the same way again.
                self._fail(key, f"launch failed: {exc}", now, events)
                continue
            events.launched.append(self._task_id(key))


def resolve_plan(graph: TaskGraph, capacity: ResourceRequest) -> dict[str, Any]:
    """Describe the schedule of a graph without launching anything.

    Args:
        graph: Validated graph.
        capacity: Total resources of the allocation.

    Returns:
        JSON-compatible plan with waves, the first-wave admission and the critical path.

    Raises:
        DagError: If a task can never fit the capacity.
    """
    _check_capacity(graph, capacity)
    depth: dict[str, int] = {}
    finish: dict[str, int] = {}
    for key, node in graph.nodes.items():
        depth[key] = 1 + max((depth[dep] for dep in node.dependencies), default=-1)
        finish[key] = node.spec.expected_wall_seconds + max(
            (finish[dep] for dep in node.dependencies), default=0
        )
    remaining = list(_amounts(capacity))
    launch_now: list[str] = []
    waiting: list[str] = []
    for node in graph.nodes.values():
        if node.dependencies:
            continue
        if _fits(node.spec.resources, remaining):
            remaining = _subtract(remaining, node.spec.resources)
            launch_now.append(node.spec.task_id)
        else:
            waiting.append(node.spec.task_id)
    tasks = []
    for key, node in graph.nodes.items():
        spec = node.spec
        tasks.append(
            {
                "task_id": spec.task_id,
                "aliases": list(node.aliases),
                "key": key,
                "kind": spec.kind.value,
                "wave": depth[key],
                "depends_on": sorted(graph.nodes[dep].spec.task_id for dep in node.dependencies),
                "resources": {
                    "cpus": spec.resources.cpus,
                    "memory_gib": spec.resources.memory_bytes / GIB,
                    "gpus": spec.resources.gpus,
                    "gpu_memory_gib": spec.resources.gpu_memory_bytes / GIB,
                    "scratch_gib": spec.resources.scratch_bytes / GIB,
                },
                "expected_wall_seconds": spec.expected_wall_seconds,
                "max_attempts": spec.retry.max_attempts,
            }
        )
    return {
        "schema_version": 1,
        "graph_fingerprint": graph.fingerprint,
        "node_count": len(graph.nodes),
        "task_count": sum(len(node.aliases) for node in graph.nodes.values()),
        "deduplicated_task_count": sum(len(node.aliases) - 1 for node in graph.nodes.values()),
        "first_wave_launch": launch_now,
        "first_wave_waiting_for_capacity": waiting,
        "critical_path_wall_seconds": max(finish.values()),
        "tasks": tasks,
        "slurm_launches": 0,
    }


def _capacity_from_args(args: argparse.Namespace) -> ResourceRequest:
    """Build the allocation capacity from parsed command-line values.

    Args:
        args: Parsed ``resolve`` arguments.

    Returns:
        Capacity request.
    """
    return ResourceRequest(
        cpus=args.cpus,
        memory_bytes=int(args.memory_gib * GIB),
        gpus=args.gpus,
        gpu_memory_bytes=int(args.gpu_memory_gib * GIB),
        scratch_bytes=int(args.scratch_gib * GIB),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Print the dry-resolved schedule of a task graph file. Never launches work.

    Args:
        argv: Command-line arguments, or None for ``sys.argv``.

    Returns:
        Process exit status: 0 on success, 2 when the graph or capacity is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help="dry-resolve a task graph; launches nothing")
    resolve.add_argument("--graph", type=Path, required=True)
    resolve.add_argument("--cpus", type=int, required=True)
    resolve.add_argument("--memory-gib", type=float, required=True)
    resolve.add_argument("--gpus", type=int, default=0)
    resolve.add_argument("--gpu-memory-gib", type=float, default=0.0)
    resolve.add_argument("--scratch-gib", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        data: Mapping[str, Any] = yaml.safe_load(args.graph.read_text(encoding="utf-8"))
        plan = resolve_plan(task_graph_from_mapping(data), _capacity_from_args(args))
    except (DagError, ValueError, OSError, TypeError, yaml.YAMLError) as exc:
        print(f"task graph rejected: {exc}")
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
