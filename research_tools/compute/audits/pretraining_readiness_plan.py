"""Validated plan contracts for the pre-training readiness runner."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN_EXECUTABLES = {"salloc", "sbatch", "scancel", "srun"}
_TASK_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_BARRIER_ID = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """One direct-process node in the readiness DAG."""

    task_id: str
    lane: str
    description: str
    depends_on: tuple[str, ...]
    resource_lock: str | None
    command: tuple[str, ...]
    artifact_roots: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BarrierSpec:
    """Named collection of checks used to determine whether pretraining may start."""

    barrier_id: str
    description: str
    requires: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReadinessPlan:
    """Validated immutable execution plan loaded from YAML."""

    schema_version: str
    tasks: tuple[TaskSpec, ...]
    barriers: tuple[BarrierSpec, ...]
    common_external_scientific_gates: tuple[str, ...]
    price_external_scientific_gates: tuple[str, ...]
    common_barriers: tuple[str, ...]
    price_barriers: tuple[str, ...]

    @property
    def external_scientific_gates(self) -> tuple[str, ...]:
        """Return all external gates in the legacy flat-list shape.

        Returns:
            Tuple of the common external scientific gates followed by the price-specific external
            scientific gates.
        """
        return self.common_external_scientific_gates + self.price_external_scientific_gates


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    """Validate and return a mapping node.

    Args:
        value: Parsed configuration value.
        label: Field label used in validation errors.

    Returns:
        Mapping view of ``value``.

    Raises:
        ValueError: If ``value`` is not a mapping.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _sequence(value: Any, label: str) -> list[Any]:
    """Validate and return a list node.

    Args:
        value: Parsed configuration value.
        label: Field label used in validation errors.

    Returns:
        List view of ``value``.

    Raises:
        ValueError: If ``value`` is not a list.
    """
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _validate_command(command: tuple[str, ...]) -> None:
    """Reject empty commands, shell strings, and Slurm scheduler commands.

    Args:
        command: Direct-process argv tokens.

    Raises:
        ValueError: If the command has an empty token, names a forbidden executable (directly,
            inside
            a token, or in a script it runs), or is a shell task that does not name a script file.
    """
    if not command or any(not token.strip() for token in command):
        raise ValueError("task command must contain non-empty argv tokens")
    for token in command:
        executable = Path(token).name.lower()
        if executable in FORBIDDEN_EXECUTABLES:
            raise ValueError(f"forbidden executable in readiness DAG: {executable}")
        for forbidden in FORBIDDEN_EXECUTABLES:
            if re.search(rf"(?<![\w.-]){forbidden}(?![\w.-])", token):
                raise ValueError(f"forbidden executable in readiness DAG: {forbidden}")
    if Path(command[0]).name.lower() in {"bash", "sh"}:
        if len(command) < 2 or command[1] in {"-c", "-lc", "-ec"}:
            raise ValueError("readiness DAG shell tasks must name a script file")
        script_path = Path(command[1])
        if not script_path.is_absolute():
            script_path = ROOT / script_path
        if script_path.is_file():
            contents = script_path.read_text(encoding="utf-8")
            for executable in FORBIDDEN_EXECUTABLES:
                if re.search(rf"(?<![\w.-]){executable}(?![\w.-])", contents):
                    raise ValueError(
                        f"readiness shell task contains forbidden scheduler command: {executable}"
                    )


def _validate_dag(tasks: tuple[TaskSpec, ...]) -> None:
    """Validate task identities, dependency references, and acyclicity.

    Args:
        tasks: Parsed task definitions.

    Raises:
        ValueError: If the plan has no tasks, has duplicate or invalid task IDs, lanes,
            dependencies,
            or resource locks, references unknown dependencies, depends on itself, or contains a
            cycle.
    """
    ids = [task.task_id for task in tasks]
    if not tasks:
        raise ValueError("pretraining readiness plan must contain tasks")
    if len(ids) != len(set(ids)):
        raise ValueError("pretraining readiness task IDs must be unique")
    known = set(ids)
    by_id = {task.task_id: task for task in tasks}
    for task in tasks:
        if not _TASK_ID.fullmatch(task.task_id):
            raise ValueError(f"invalid readiness task ID: {task.task_id!r}")
        if task.lane not in {"A", "B", "C", "D", "E", "F"}:
            raise ValueError(f"{task.task_id} has an invalid lane: {task.lane!r}")
        if len(task.depends_on) != len(set(task.depends_on)):
            raise ValueError(f"{task.task_id} has duplicate dependencies")
        if task.resource_lock is not None and not re.fullmatch(
            r"[a-z][a-z0-9_]*", task.resource_lock
        ):
            raise ValueError(f"{task.task_id} has an invalid resource lock")
        unknown = set(task.depends_on) - known
        if unknown:
            raise ValueError(f"{task.task_id} has unknown dependencies: {sorted(unknown)}")
        if task.task_id in task.depends_on:
            raise ValueError(f"{task.task_id} cannot depend on itself")

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        """Visit one task and its dependencies depth-first, rejecting cycles.

        Args:
            task_id: Identifier of the task to visit. Its dependencies are visited first.

        Raises:
            ValueError: If the traversal reaches a task that is already on the current path.
        """
        if task_id in visited:
            return
        if task_id in visiting:
            raise ValueError(f"cycle detected at pretraining readiness task {task_id}")
        visiting.add(task_id)
        for dependency in by_id[task_id].depends_on:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task_id in ids:
        visit(task_id)


def _parse_tasks(root: Mapping[str, Any]) -> tuple[TaskSpec, ...]:
    """Parse task records and validate the resulting dependency graph.

    Args:
        root: Parsed readiness-plan mapping.

    Returns:
        Immutable validated task specifications.

    Raises:
        ValueError: If a task record lacks a non-empty ID, lane, or description.
    """
    tasks: list[TaskSpec] = []
    for index, value in enumerate(_sequence(root.get("tasks"), "tasks")):
        row = _mapping(value, f"tasks[{index}]")
        command = tuple(str(token) for token in _sequence(row.get("command"), "command"))
        _validate_command(command)
        task = TaskSpec(
            task_id=str(row.get("id", "")).strip(),
            lane=str(row.get("lane", "")).strip(),
            description=str(row.get("description", "")).strip(),
            depends_on=tuple(
                str(item) for item in _sequence(row.get("depends_on", []), "depends_on")
            ),
            resource_lock=(None if row.get("resource_lock") is None else str(row["resource_lock"])),
            command=command,
            artifact_roots=tuple(
                str(item) for item in _sequence(row.get("artifact_roots", []), "artifact_roots")
            ),
        )
        if not task.task_id or not task.lane or not task.description:
            raise ValueError("each task requires non-empty id, lane, and description")
        tasks.append(task)

    task_tuple = tuple(tasks)
    _validate_dag(task_tuple)
    return task_tuple


def _parse_barriers(
    root: Mapping[str, Any], tasks: tuple[TaskSpec, ...]
) -> tuple[BarrierSpec, ...]:
    """Parse and validate named barriers against the task inventory.

    Args:
        root: Parsed readiness-plan mapping.
        tasks: Validated tasks referenced by barrier requirements.

    Returns:
        Immutable barrier specifications.

    Raises:
        ValueError: If a barrier ID or description is invalid, a barrier requires no task or an
            unknown task, or barrier IDs repeat.
    """
    known = {task.task_id for task in tasks}
    barriers: list[BarrierSpec] = []
    for index, value in enumerate(_sequence(root.get("barriers"), "barriers")):
        row = _mapping(value, f"barriers[{index}]")
        barrier = BarrierSpec(
            barrier_id=str(row.get("id", "")).strip(),
            description=str(row.get("description", "")).strip(),
            requires=tuple(str(item) for item in _sequence(row.get("requires", []), "requires")),
        )
        if not _BARRIER_ID.fullmatch(barrier.barrier_id) or not barrier.description:
            raise ValueError("each barrier requires a valid id and description")
        if not barrier.requires:
            raise ValueError(f"barrier {barrier.barrier_id} must require at least one task")
        unknown = set(barrier.requires) - known
        if unknown:
            raise ValueError(f"barrier references unknown tasks: {sorted(unknown)}")
        barriers.append(barrier)
    barrier_ids = [barrier.barrier_id for barrier in barriers]
    if len(barrier_ids) != len(set(barrier_ids)):
        raise ValueError("pretraining readiness barrier IDs must be unique")
    return tuple(barriers)


def _parse_external_gates(
    root: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse common and PRICE-only gates outside implementation readiness.

    Args:
        root: Parsed readiness-plan mapping.

    Returns:
        Unique common gates and PRICE-only gates.

    Raises:
        ValueError: If a gate list is empty or contains a blank or duplicate entry, or the common
            common and
            PRICE-only gate sets overlap.
    """
    value = root.get("external_scientific_gates")
    if isinstance(value, Mapping):
        common = tuple(
            str(item) for item in _sequence(value.get("common"), "common scientific gates")
        )
        price = tuple(
            str(item) for item in _sequence(value.get("price", []), "PRICE scientific gates")
        )
    else:
        # A single gate list has no PRICE split, so every gate is a common prerequisite.
        common = tuple(str(item) for item in _sequence(value, "external_scientific_gates"))
        price = ()
    if not common or any(not item for item in common + price):
        raise ValueError("scientific gates must remain explicit and external")
    if len(common) != len(set(common)) or len(price) != len(set(price)):
        raise ValueError("external scientific gates must be unique")
    if set(common) & set(price):
        raise ValueError("common and PRICE scientific gates must be disjoint")
    return common, price


def load_plan(path: Path) -> ReadinessPlan:
    """Load and validate the pre-training readiness workflow.

    Args:
        path: YAML path containing the DAG.

    Returns:
        Validated readiness plan.

    Raises:
        ValueError: If the schema version is unsupported, the plan claims to authorize scientific
            training, the authorization barriers are empty, duplicated, unknown, or overlapping, or
            any
            field fails its validator.
    """
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    root = _mapping(raw, "pretraining readiness plan")
    if root.get("schema_version") not in {
        "pretraining-parallel-readiness-v1",
        "pretraining-parallel-readiness-v2",
    }:
        raise ValueError("unsupported pretraining readiness plan schema")
    if root.get("scientific_training_authorization") != "never_from_this_plan_alone":
        raise ValueError("execution DAG must not self-authorize scientific training")

    tasks = _parse_tasks(root)
    barriers = _parse_barriers(root, tasks)
    common_external, price_external = _parse_external_gates(root)
    authorization = _mapping(root.get("authorization_barriers"), "authorization_barriers")
    common = tuple(str(item) for item in _sequence(authorization.get("common"), "common barriers"))
    price = tuple(str(item) for item in _sequence(authorization.get("price"), "PRICE barriers"))
    barrier_ids = {barrier.barrier_id for barrier in barriers}
    if not common or not price or len(set(common)) != len(common) or len(set(price)) != len(price):
        raise ValueError("common and PRICE authorization barriers must be non-empty and unique")
    if set(common) & set(price) or not set(common + price) <= barrier_ids:
        raise ValueError("authorization barriers must reference disjoint known barriers")
    return ReadinessPlan(
        str(root["schema_version"]),
        tasks,
        barriers,
        common_external,
        price_external,
        common,
        price,
    )


def expand_token(token: str, *, python: str, run_root: Path, source_sha: str) -> str:
    """Expand approved execution-plan placeholders.

    Args:
        token: Raw command or artifact token.
        python: Selected Python executable.
        run_root: Output root for this execution.
        source_sha: Current Git commit.

    Returns:
        Expanded token.

    Raises:
        ValueError: If a placeholder remains unresolved after expansion.
    """
    replacements = {
        "{python}": python,
        "{repo}": str(ROOT),
        "{run_root}": str(run_root),
        "{source_sha}": source_sha,
    }
    result = token
    for key, value in replacements.items():
        result = result.replace(key, value)
    if "{" in result or "}" in result:
        raise ValueError(f"unresolved placeholder in token: {token}")
    return result


def resolve_task(
    task: TaskSpec,
    *,
    python: str,
    run_root: Path,
    source_sha: str,
) -> TaskSpec:
    """Expand one task's command and artifact paths.

    Args:
        task: Parsed task.
        python: Selected Python executable.
        run_root: Execution output root.
        source_sha: Current Git SHA.

    Returns:
        Fully expanded task.

    Raises:
        ValueError: If a declared artifact root resolves outside the run root.
    """
    command = tuple(
        expand_token(token, python=python, run_root=run_root, source_sha=source_sha)
        for token in task.command
    )
    _validate_command(command)
    artifact_roots = tuple(
        expand_token(token, python=python, run_root=run_root, source_sha=source_sha)
        for token in task.artifact_roots
    )
    for raw_path in artifact_roots:
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        try:
            path.resolve().relative_to(run_root.resolve())
        except ValueError as exc:
            raise ValueError(f"declared artifact root must be inside run root: {raw_path}") from exc
    return TaskSpec(
        task.task_id,
        task.lane,
        task.description,
        task.depends_on,
        task.resource_lock,
        command,
        artifact_roots,
    )


def plan_summary(plan: ReadinessPlan) -> dict[str, Any]:
    """Return a non-executing JSON summary of the DAG.

    Args:
        plan: Validated readiness plan.

    Returns:
        Plan summary with authorization disabled.
    """
    by_barrier = {barrier.barrier_id: barrier for barrier in plan.barriers}
    by_task = {task.task_id: task for task in plan.tasks}

    def closure(barrier_ids: tuple[str, ...]) -> list[str]:
        """Return task IDs reachable from the named barriers' required tasks via dependencies.

        Args:
            barrier_ids: Barrier identifiers. The required tasks of each barrier seed the traversal.

        Returns:
            List of task IDs reachable from those required tasks through ``depends_on``, in the
            order the tasks appear in the plan. Each task appears once.
        """
        pending = [task for barrier_id in barrier_ids for task in by_barrier[barrier_id].requires]
        selected: set[str] = set()
        while pending:
            task_id = pending.pop()
            if task_id in selected:
                continue
            selected.add(task_id)
            pending.extend(by_task[task_id].depends_on)
        return [task.task_id for task in plan.tasks if task.task_id in selected]

    return {
        "schema_version": plan.schema_version,
        "executes_commands": False,
        "tasks": [
            {
                "id": task.task_id,
                "lane": task.lane,
                "depends_on": list(task.depends_on),
                "resource_lock": task.resource_lock,
                "command": list(task.command),
                "artifact_roots": list(task.artifact_roots),
            }
            for task in plan.tasks
        ],
        "barriers": [asdict(barrier) for barrier in plan.barriers],
        "authorization_dependency_closures": {
            "common": {
                "barriers": list(plan.common_barriers),
                "tasks": closure(plan.common_barriers),
                "external_scientific_gates": list(plan.common_external_scientific_gates),
            },
            "price": {
                "barriers": list(plan.common_barriers + plan.price_barriers),
                "tasks": closure(plan.common_barriers + plan.price_barriers),
                "external_scientific_gates": list(
                    plan.common_external_scientific_gates + plan.price_external_scientific_gates
                ),
            },
        },
        "external_scientific_gates": list(plan.external_scientific_gates),
        "external_scientific_gate_scopes": {
            "common": list(plan.common_external_scientific_gates),
            "price": list(plan.price_external_scientific_gates),
        },
        "scientific_training_authorized": False,
        "price_training_authorized": False,
    }
