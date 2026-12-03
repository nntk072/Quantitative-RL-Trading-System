"""Offline Launcher adapter that describes task attempts for worker dispatch.

``DispatchLauncher`` implements the controller's ``Launcher`` seam. For each
attempt it builds a self-contained ``DispatchRequest`` and hands it to a
``DispatchSink``. The adapter starts no process, writes no queue file and
contacts no scheduler. A sink is the only exit from the controller, so the
live binding to ``compute/slurm/worker_dispatch.py`` is a separate decision:
it is not supplied here, and the live switch of ``experiments/runs/execution.py``
stays with its owner (EXECUTION-DAG ledger entry).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_controller import AttemptSpec, ProbeState
from experiments.runs.task_graph import DagError, TaskNode


@dataclass(frozen=True, slots=True)
class DispatchRequest:
    """One task attempt, described completely enough for a sink to dispatch it.

    Attributes:
        task_key: Idempotency key of the node.
        task_id: Declared identifier of the node's first alias.
        attempt_id: Attempt directory name.
        attempt_number: One-based attempt count for the node.
        attempt_dir: Directory the worker must publish into.
        kind: Node kind value.
        resources: Resource request of the node.
        expected_wall_seconds: Expected wall time of the node.
        params: JSON parameters that define the scientific identity of the task.
    """

    task_key: str
    task_id: str
    attempt_id: str
    attempt_number: int
    attempt_dir: Path
    kind: str
    resources: ResourceRequest
    expected_wall_seconds: int
    params: Mapping[str, Any]

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible view of the request.

        Returns:
            Mapping with plain strings, integers and the node parameters.
        """
        return {
            "task_key": self.task_key,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "attempt_number": self.attempt_number,
            "attempt_dir": str(self.attempt_dir),
            "kind": self.kind,
            "resources": {
                "cpus": self.resources.cpus,
                "memory_bytes": self.resources.memory_bytes,
                "gpus": self.resources.gpus,
                "gpu_memory_bytes": self.resources.gpu_memory_bytes,
                "scratch_bytes": self.resources.scratch_bytes,
            },
            "expected_wall_seconds": self.expected_wall_seconds,
            "params": dict(self.params),
        }


class DispatchSink(Protocol):
    """Destination for dispatch requests and the source of attempt liveness."""

    def submit(self, request: DispatchRequest) -> None:
        """Hand one attempt to the dispatch mechanism.

        Args:
            request: Self-contained description of the attempt.
        """

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Report whether a submitted attempt is still running.

        Args:
            attempt: Attempt to observe.

        Returns:
            Observed state; ``UNKNOWN`` when the sink cannot tell.
        """


def build_request(attempt: AttemptSpec, node: TaskNode) -> DispatchRequest:
    """Describe one controller attempt as a dispatch request.

    Args:
        attempt: Identity and output location chosen by the controller.
        node: Resolved node the attempt belongs to.

    Returns:
        Dispatch request for the attempt.

    Raises:
        DagError: If the attempt does not belong to the node, or its directory
            is not the one derived from its identity.
    """
    if attempt.task_key != node.key:
        raise DagError(f"attempt for {attempt.task_key} was given node {node.key}")
    if attempt.attempt_dir.parts[-2:] != (attempt.task_key, attempt.attempt_id):
        raise DagError(f"attempt directory does not match attempt {attempt.attempt_id}")
    spec = node.spec
    return DispatchRequest(
        task_key=attempt.task_key,
        task_id=attempt.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=attempt.attempt_number,
        attempt_dir=attempt.attempt_dir,
        kind=spec.kind.value,
        resources=spec.resources,
        expected_wall_seconds=spec.expected_wall_seconds,
        params=spec.params,
    )


class DispatchLauncher:
    """Launcher that routes each attempt to a sink and starts nothing itself."""

    def __init__(self, sink: DispatchSink) -> None:
        """Bind the adapter to the sink that receives requests.

        Args:
            sink: Destination for dispatch requests and liveness probes.
        """
        self._sink = sink

    def launch(self, attempt: AttemptSpec, node: TaskNode) -> None:
        """Build the request for an attempt and submit it to the sink.

        A submission that fails with an OSError is transient: the controller
        applies the node's retry policy. Any other refusal fails the node at
        once. The adapter never retries on its own.

        Args:
            attempt: Attempt to dispatch.
            node: Resolved node with its resource request.
        """
        self._sink.submit(build_request(attempt, node))

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Return the liveness that the sink reports for an attempt.

        Args:
            attempt: Attempt to observe.

        Returns:
            Observed state from the sink.
        """
        return self._sink.probe(attempt)
