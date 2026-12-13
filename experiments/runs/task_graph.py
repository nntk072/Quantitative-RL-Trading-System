"""Immutable experiment task specs and the validated, deduplicated task graph.

A task node is an immutable spec: kind, dependencies, required inputs, resource
request, retry policy and parameters. Its idempotency key hashes only the
semantic content (kind, parameters, required input names and the keys of its
dependencies), so identical arms resolve to one node while every arm keeps its
own membership. Resource requests, retry policy and expected wall time are
execution settings, not scientific identity, and do not enter the key.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from artifacts.identity import artifact_id
from compute.slurm.admission import ResourceRequest

GIB = 1024**3
MAX_ATTEMPTS_CEILING = 3
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_INPUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TASK_KEYS = frozenset(
    {
        "id",
        "kind",
        "depends_on",
        "required_inputs",
        "resources",
        "expected_wall_seconds",
        "retry",
        "params",
        "input_digests",
    }
)
_RESOURCE_KEYS = frozenset({"cpus", "memory_gib", "gpus", "gpu_memory_gib", "scratch_gib"})
_RETRY_KEYS = frozenset({"max_attempts", "allow_accelerator_retry"})
_GRAPH_KEYS = frozenset({"schema_version", "tasks"})


class TaskKind(StrEnum):
    """Closed set of experiment task node kinds."""

    INGEST = "ingest"
    VALIDATE_DATA = "validate_data"
    BUILD_FEATURES = "build_features"
    FIT_TRANSFORM = "fit_transform"
    BENCHMARK = "benchmark"
    TRAIN = "train"
    EVALUATE = "evaluate"
    RECONCILE = "reconcile"
    ANALYZE = "analyze"
    PUBLISH = "publish"


class DagError(ValueError):
    """A task spec or graph violates a structural rule; nothing is launched."""


class DuplicateTaskError(DagError):
    """Two task specs share one task identifier."""


class UnknownDependencyError(DagError):
    """A task depends on an identifier that no spec declares."""


class CycleError(DagError):
    """The dependency relation contains a cycle.

    Attributes:
        cycle: Task identifiers along one cycle, first identifier repeated last.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        """Record the cycle and name it in the message.

        Args:
            cycle: Task identifiers along one cycle, first identifier repeated last.
        """
        self.cycle = cycle
        super().__init__("task graph contains a cycle: " + " -> ".join(cycle))


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How many attempts a task may get after interruption.

    Attributes:
        max_attempts: Total attempts allowed, including the first (1 to 3).
        allow_accelerator_retry: Explicit opt-in for retrying a task that requests GPUs.
    """

    max_attempts: int = 1
    allow_accelerator_retry: bool = False

    def __post_init__(self) -> None:
        """Reject attempt budgets outside the allowed range."""
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS_CEILING:
            raise DagError(f"max_attempts must be between 1 and {MAX_ATTEMPTS_CEILING}")


def _freeze_params(params: Mapping[str, Any]) -> Mapping[str, Any]:
    """Copy parameters through canonical JSON so later caller mutation cannot change a spec.

    Args:
        params: Caller-supplied parameter mapping.

    Returns:
        Read-only mapping with JSON-normalized values.
    """
    try:
        copied = json.loads(json.dumps(dict(params), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise DagError(f"task parameters must be strict JSON values: {exc}") from exc
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Immutable description of one task node.

    Attributes:
        task_id: Unique human identifier within one graph.
        kind: Node kind.
        resources: Resource request used for admission and dry resolve.
        expected_wall_seconds: Expected wall time, used for the critical path estimate.
        depends_on: Task identifiers that must succeed first.
        required_inputs: Logical output names that a dependency must publish.
        retry: Attempt budget after interruption.
        params: JSON parameters that define the scientific identity of the task.
        input_digests: SHA-256 of each input the task reads, such as an artifact manifest or the
            data-schema fingerprint. They are part of the node identity, so a changed input gives
            a different node key and a resume over the old graph is refused.
    """

    task_id: str
    kind: TaskKind
    resources: ResourceRequest
    expected_wall_seconds: int
    depends_on: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    input_digests: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Validate identifiers, dependencies, retry policy and parameters."""
        if not _TASK_ID.fullmatch(self.task_id):
            raise DagError(f"unsafe task identifier: {self.task_id!r}")
        object.__setattr__(self, "kind", TaskKind(self.kind))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "required_inputs", tuple(self.required_inputs))
        if len(set(self.depends_on)) != len(self.depends_on):
            raise DagError(f"{self.task_id}: duplicate dependency")
        if self.task_id in self.depends_on:
            raise DagError(f"{self.task_id}: task depends on itself")
        if len(set(self.required_inputs)) != len(self.required_inputs) or any(
            not name.strip() for name in self.required_inputs
        ):
            raise DagError(f"{self.task_id}: required inputs must be unique and non-empty")
        if self.expected_wall_seconds < 1:
            raise DagError(f"{self.task_id}: expected wall time must be positive")
        if (
            self.resources.gpus
            and self.retry.max_attempts > 1
            and not (self.retry.allow_accelerator_retry)
        ):
            raise DagError(
                f"{self.task_id}: accelerator work may not be retried without an explicit policy"
            )
        object.__setattr__(self, "params", _freeze_params(self.params))
        for name, digest in self.input_digests.items():
            if not _INPUT_NAME.fullmatch(name):
                raise DagError(f"{self.task_id}: unsafe input digest name {name!r}")
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise DagError(f"{self.task_id}: input {name} digest must be 64 lowercase hex")
        object.__setattr__(
            self, "input_digests", MappingProxyType(dict(sorted(self.input_digests.items())))
        )


@dataclass(frozen=True, slots=True)
class TaskNode:
    """One deduplicated node of the resolved graph.

    Attributes:
        key: Idempotency key shared by every arm that resolves to this node.
        spec: Canonical spec, taken from the first alias in topological order.
        dependencies: Keys of the direct dependencies, sorted and unique.
        aliases: Task identifiers that share this node, in declaration order.
        position: Topological position, stable for a given graph.
    """

    key: str
    spec: TaskSpec
    dependencies: tuple[str, ...]
    aliases: tuple[str, ...]
    position: int


def _semantic_payload(spec: TaskSpec, dependency_keys: tuple[str, ...]) -> dict[str, Any]:
    """Collect the content that defines a task's scientific identity.

    Args:
        spec: Task spec being keyed.
        dependency_keys: Idempotency keys of its direct dependencies.

    Returns:
        JSON-compatible mapping hashed into the node key.
    """
    payload: dict[str, Any] = {
        "kind": spec.kind.value,
        "params": dict(spec.params),
        "required_inputs": sorted(spec.required_inputs),
        "dependencies": list(dependency_keys),
    }
    if spec.input_digests:  # Added only when present, so existing node keys do not change.
        payload["input_digests"] = dict(spec.input_digests)
    return payload


def _topological_task_order(specs: Mapping[str, TaskSpec]) -> tuple[str, ...]:
    """Order task identifiers so each follows its dependencies; reject cycles.

    Args:
        specs: Specs keyed by task identifier, in declaration order.

    Returns:
        Task identifiers in a deterministic dependency-respecting order.

    Raises:
        CycleError: If the dependency relation contains a cycle.
    """
    indegree = {task_id: len(spec.depends_on) for task_id, spec in specs.items()}
    dependents: dict[str, list[str]] = {task_id: [] for task_id in specs}
    for task_id, spec in specs.items():
        for dependency in spec.depends_on:
            dependents[dependency].append(task_id)
    ready = deque(task_id for task_id in specs if indegree[task_id] == 0)
    order: list[str] = []
    while ready:
        task_id = ready.popleft()
        order.append(task_id)
        for dependent in dependents[task_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
    if len(order) == len(specs):
        return tuple(order)
    leftover = [task_id for task_id in specs if indegree[task_id] > 0]
    walk: list[str] = [leftover[0]]
    seen = {leftover[0]: 0}
    while True:
        nxt = next(dep for dep in specs[walk[-1]].depends_on if indegree[dep] > 0)
        if nxt in seen:
            raise CycleError(tuple(walk[seen[nxt] :] + [nxt]))
        seen[nxt] = len(walk)
        walk.append(nxt)


class TaskGraph:
    """Validated, deduplicated graph of task nodes with a stable fingerprint."""

    def __init__(self, specs: Iterable[TaskSpec]) -> None:
        """Validate the specs and resolve them into deduplicated nodes.

        Args:
            specs: Task specs in declaration order.

        Raises:
            DuplicateTaskError: If two specs share a task identifier.
            UnknownDependencyError: If a dependency names no declared task.
            CycleError: If the dependency relation contains a cycle.
            DagError: If identical semantic nodes disagree on resources or retry policy.
        """
        by_id: dict[str, TaskSpec] = {}
        for spec in specs:
            if spec.task_id in by_id:
                raise DuplicateTaskError(f"duplicate task identifier: {spec.task_id}")
            by_id[spec.task_id] = spec
        for spec in by_id.values():
            for dependency in spec.depends_on:
                if dependency not in by_id:
                    raise UnknownDependencyError(
                        f"{spec.task_id} depends on unknown task {dependency}"
                    )
        nodes: dict[str, TaskNode] = {}
        keys: dict[str, str] = {}
        for position, task_id in enumerate(_topological_task_order(by_id)):
            spec = by_id[task_id]
            dependency_keys = tuple(sorted({keys[dep] for dep in spec.depends_on}))
            key = artifact_id("experiment_task", _semantic_payload(spec, dependency_keys)).digest
            keys[task_id] = key
            existing = nodes.get(key)
            if existing is None:
                nodes[key] = TaskNode(key, spec, dependency_keys, (task_id,), position)
                continue
            if (
                existing.spec.resources,
                existing.spec.retry,
                existing.spec.expected_wall_seconds,
            ) != (
                spec.resources,
                spec.retry,
                spec.expected_wall_seconds,
            ):
                raise DagError(
                    f"shared arms {existing.aliases[0]} and {task_id} disagree on resources, "
                    "retry policy or expected wall time"
                )
            nodes[key] = replace(existing, aliases=(*existing.aliases, task_id))
        self._nodes = nodes
        self._keys = keys
        dependents: dict[str, list[str]] = {key: [] for key in nodes}
        for node in nodes.values():
            for dependency in node.dependencies:
                dependents[dependency].append(node.key)
        self._dependents = {key: tuple(values) for key, values in dependents.items()}
        self._fingerprint = artifact_id("experiment_task_graph", sorted(nodes)).digest

    @property
    def nodes(self) -> Mapping[str, TaskNode]:
        """Return nodes keyed by idempotency key, in topological order.

        Returns:
            Read-only mapping from idempotency key to node.
        """
        return MappingProxyType(self._nodes)

    @property
    def fingerprint(self) -> str:
        """Return the digest of the sorted node keys, identifying the frozen design.

        Returns:
            Hex digest that changes whenever any node key changes.
        """
        return self._fingerprint

    def key_for(self, task_id: str) -> str:
        """Return the idempotency key that a task identifier resolves to.

        Args:
            task_id: Task identifier from the declared specs.

        Returns:
            Idempotency key of the shared node.

        Raises:
            DagError: If the identifier is not part of this graph.
        """
        try:
            return self._keys[task_id]
        except KeyError as exc:
            raise DagError(f"unknown task identifier: {task_id}") from exc

    def dependents(self, key: str) -> tuple[str, ...]:
        """Return keys of nodes that directly depend on the given node.

        Args:
            key: Idempotency key of a node in this graph.

        Returns:
            Keys of direct dependents, in topological order.
        """
        return self._dependents[key]


def _mapping(value: Any, name: str, allowed: frozenset[str]) -> Mapping[str, Any]:
    """Require a mapping with only the allowed keys.

    Args:
        value: Parsed YAML or JSON value.
        name: Location used in error messages.
        allowed: Keys the mapping may contain.

    Returns:
        The validated mapping.

    Raises:
        DagError: If the value is not a mapping or contains an unknown key.
    """
    if not isinstance(value, Mapping):
        raise DagError(f"{name} must be a mapping")
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise DagError(f"{name} has unknown fields: {', '.join(unknown)}")
    return value


def _gib_to_bytes(value: Any, name: str) -> int:
    """Convert a non-negative GiB amount to bytes.

    Args:
        value: Parsed numeric value.
        name: Field name used in error messages.

    Returns:
        Whole-byte amount.

    Raises:
        DagError: If the value is not a non-negative number.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise DagError(f"{name} must be a non-negative number")
    return int(value * GIB)


def _input_digests(raw: Any, name: str) -> Mapping[str, str]:
    """Read a task's declared input digests from its YAML mapping.

    Args:
        raw: Parsed ``input_digests`` value.
        name: Task identifier, for error messages.

    Returns:
        Mapping from input name to digest.

    Raises:
        DagError: If the value is not a mapping of names to strings.
    """
    if not isinstance(raw, Mapping):
        raise DagError(f"{name}.input_digests must be a mapping")
    return dict(raw)


def _task_from_mapping(raw: Any, index: int) -> TaskSpec:
    """Build one task spec from a parsed mapping.

    Args:
        raw: Parsed task mapping.
        index: Position in the task list, for error messages.

    Returns:
        Validated task spec.
    """
    data = _mapping(raw, f"tasks[{index}]", _TASK_KEYS)
    name = str(data.get("id", f"tasks[{index}]"))
    resources = _mapping(data.get("resources", {}), f"{name}.resources", _RESOURCE_KEYS)
    retry = _mapping(data.get("retry", {}), f"{name}.retry", _RETRY_KEYS)
    gpu_memory = _gib_to_bytes(resources.get("gpu_memory_gib", 0), f"{name}.gpu_memory_gib")
    request = ResourceRequest(
        cpus=int(resources.get("cpus", 1)),
        memory_bytes=_gib_to_bytes(resources.get("memory_gib", 1), f"{name}.memory_gib"),
        gpus=int(resources.get("gpus", 0)),
        gpu_memory_bytes=gpu_memory,
        scratch_bytes=_gib_to_bytes(resources.get("scratch_gib", 0), f"{name}.scratch_gib"),
    )
    policy = RetryPolicy(
        max_attempts=int(retry.get("max_attempts", 1)),
        allow_accelerator_retry=bool(retry.get("allow_accelerator_retry", False)),
    )
    try:
        kind = TaskKind(data.get("kind", ""))
    except ValueError as exc:
        raise DagError(f"{name}: unknown task kind {data.get('kind')!r}") from exc
    return TaskSpec(
        task_id=name,
        kind=kind,
        resources=request,
        expected_wall_seconds=int(data.get("expected_wall_seconds", 0)),
        depends_on=tuple(str(item) for item in data.get("depends_on", ())),
        required_inputs=tuple(str(item) for item in data.get("required_inputs", ())),
        retry=policy,
        params=data.get("params", {}),
        input_digests=_input_digests(data.get("input_digests", {}), name),
    )


def task_graph_from_mapping(data: Mapping[str, Any]) -> TaskGraph:
    """Build a validated task graph from a parsed YAML or JSON document.

    Unknown fields are rejected rather than ignored, so a misspelled setting cannot
    silently change the resolved design.

    Args:
        data: Parsed document with ``schema_version`` 1 and a ``tasks`` list.

    Returns:
        Validated task graph.

    Raises:
        DagError: If the document is malformed or describes an invalid graph.
    """
    root = _mapping(data, "graph", _GRAPH_KEYS)
    if root.get("schema_version") != 1:
        raise DagError("graph schema_version must be 1")
    tasks = root.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise DagError("graph must declare a non-empty tasks list")
    return TaskGraph(_task_from_mapping(raw, index) for index, raw in enumerate(tasks))
