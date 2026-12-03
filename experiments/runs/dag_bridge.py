"""Bridge from the experiment launcher to the task controller (EXECUTION-DAG live switch).

The controller owns scheduling, leases, retries and commits. The launcher keeps everything it does
per job: resume identity, checkpoint choice, artifact verification, registry completion. The bridge
connects the two. ``launch`` starts a job through the launcher's own ``start``; ``probe`` reports
whether the job process is still running; ``complete`` publishes a verified job as a committed
attempt. A job that fails verification is not committed, so the controller treats its exit as an
interruption and applies the node's retry budget.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_commit import publish_attempt
from experiments.runs.task_controller import AttemptSpec, ProbeState, TaskController
from experiments.runs.task_graph import GIB, RetryPolicy, TaskGraph, TaskKind, TaskSpec
from experiments.runs.task_state import ScientificOutcome

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
_RESULT_NAME = "result.json"


def task_id_for(job_key: str) -> str:
    """Return a task identifier that satisfies the task graph's identifier rule.

    Args:
        job_key: The launcher's job key, which may contain separators.

    Returns:
        ``job-`` followed by the key with unsafe characters replaced, at most 120 characters.
    """
    return ("job-" + _UNSAFE.sub("_", job_key))[:120]


def build_job_graph(
    job_keys: Sequence[str],
    *,
    expected_wall_seconds: int,
    max_attempts: int,
) -> TaskGraph:
    """Build one training node per job. Every node uses one CPU and one GiB of RAM.

    Args:
        job_keys: The launcher's job keys, unique.
        expected_wall_seconds: Expected wall time per job, for the deadline budget.
        max_attempts: Attempt budget per job after interruption.

    Returns:
        The validated task graph.

    Raises:
        ValueError: If a job key is duplicated after sanitising.
    """
    ids = [task_id_for(key) for key in job_keys]
    if len(set(ids)) != len(ids):
        raise ValueError("job keys collide after sanitising")
    specs = [
        TaskSpec(
            task_id=task_id,
            kind=TaskKind.TRAIN,
            resources=ResourceRequest(cpus=1, memory_bytes=GIB),
            expected_wall_seconds=expected_wall_seconds,
            retry=RetryPolicy(max_attempts=max_attempts),
            params={"key": key},
        )
        for task_id, key in zip(ids, job_keys, strict=True)
    ]
    return TaskGraph(specs)


class DagBridge:
    """Connects the launcher's job table and running processes to a task controller."""

    def __init__(
        self,
        root: Path,
        jobs: Mapping[str, dict[str, Any]],
        start: Callable[[dict[str, Any]], None],
        running: Mapping[str, tuple[Any, Any, dict[str, Any]]],
        *,
        workers: int,
        max_attempts: int,
        expected_wall_seconds: int,
    ) -> None:
        """Build the graph and the controller for the given jobs.

        Args:
            root: Directory of the controller state and attempt directories.
            jobs: Job records keyed by the launcher's job key.
            start: The launcher's ``start`` function, which launches one job.
            running: The launcher's running table, keyed by job key.
            workers: Concurrent job slots; the controller's CPU capacity.
            max_attempts: Attempt budget per job.
            expected_wall_seconds: Expected wall time per job.
        """
        self._jobs = dict(jobs)
        self._start = start
        self._running = running
        self._attempt_of_key: dict[str, AttemptSpec] = {}
        graph = build_job_graph(
            list(self._jobs),
            expected_wall_seconds=expected_wall_seconds,
            max_attempts=max_attempts,
        )
        self.graph = graph
        self.controller = TaskController(
            graph,
            root,
            _Launcher(self),
            capacity=ResourceRequest(cpus=max(1, workers), memory_bytes=max(1, workers) * GIB),
        )

    def open(self) -> None:
        """Acquire the controller lock and load its state."""
        self.controller.__enter__()

    def close(self) -> None:
        """Release the controller lock."""
        self.controller.__exit__(None, None, None)

    def step(self) -> None:
        """Run one controller step: probe running attempts, retry, and launch ready jobs."""
        self.controller.step()

    def finished(self) -> bool:
        """Return True when every job node is succeeded, failed or blocked.

        Returns:
            True when every job node is succeeded, failed or blocked.
        """
        terminal = {"succeeded", "failed", "blocked"}
        return all(
            getattr(node.status, "value", node.status) in terminal
            for node in self.controller.state.nodes.values()
        )

    def complete(self, job_key: str, run_dir: Path) -> None:
        """Publish a verified job as a committed attempt.

        Args:
            job_key: The launcher's job key of the verified job.
            run_dir: The run directory whose verification passed.

        Raises:
            KeyError: If no controller attempt is known for the job.
            OSError: If the result file cannot be written.
        """
        spec = self._attempt_of_key[job_key]
        spec.attempt_dir.mkdir(parents=True, exist_ok=True)
        (spec.attempt_dir / _RESULT_NAME).write_text(
            json.dumps({"key": job_key, "run_dir": str(run_dir)}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        publish_attempt(
            spec.attempt_dir,
            task_key=spec.task_key,
            attempt_id=spec.attempt_id,
            outputs={"result": _RESULT_NAME},
            outcome=ScientificOutcome.COMPLETED,
        )


class _Launcher:
    """The controller's launcher seam, implemented on the bridge."""

    def __init__(self, bridge: DagBridge) -> None:
        """Bind the launcher to the bridge that owns the job table.

        Args:
            bridge: Bridge whose job table the launcher uses.
        """
        self._bridge = bridge

    def launch(self, attempt: AttemptSpec, node: Any) -> None:
        """Record the attempt under its task key and start that job.

        Args:
            attempt: Attempt to run; its task key selects the job.
            node: Scheduler node whose ``key`` parameter names the job.
        """
        key = str(node.spec.params["key"])
        self._bridge._attempt_of_key[key] = attempt
        self._bridge._start(self._bridge._jobs[key])

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Return the state of the job that carries this attempt's task.

        Args:
            attempt: Attempt whose job state is wanted.

        Returns:
            Probe state of the job that carries this attempt.
        """
        key = next(
            (
                k
                for k, spec in self._bridge._attempt_of_key.items()
                if spec.task_key == attempt.task_key
            ),
            None,
        )
        if key is None:
            return ProbeState.UNKNOWN
        entry = self._bridge._running.get(key)
        if entry is None or entry[0].poll() is not None:
            return ProbeState.EXITED
        return ProbeState.RUNNING
