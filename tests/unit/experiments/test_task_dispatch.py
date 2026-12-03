"""The dispatch adapter describes attempts for a sink and never starts a process itself."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_commit import publish_attempt
from experiments.runs.task_controller import AttemptSpec, ProbeState, TaskController
from experiments.runs.task_dispatch import DispatchLauncher, DispatchRequest, build_request
from experiments.runs.task_graph import GIB, DagError, RetryPolicy, TaskGraph, TaskKind, TaskSpec
from experiments.runs.task_state import ScientificOutcome, TaskStatus


class Clock:
    """Fixed epoch-seconds source."""

    def __call__(self) -> float:
        """Return the fixed time.

        Returns:
            Epoch seconds.
        """
        return 1000.0


class RecordingSink:
    """Sink fixture that records requests and can refuse a scripted number of them."""

    def __init__(self, refuse: int = 0) -> None:
        """Start with no requests and the given number of refusals.

        Args:
            refuse: Submissions to refuse before accepting.
        """
        self.requests: list[DispatchRequest] = []
        self.probes: dict[tuple[str, str], ProbeState] = {}
        self._refusals = refuse

    def submit(self, request: DispatchRequest) -> None:
        """Record a request, or refuse it while refusals remain.

        Args:
            request: Dispatch request.

        Raises:
            OSError: While scripted refusals remain; a refused queue is transient I/O.
        """
        if self._refusals:
            self._refusals -= 1
            raise OSError("queue refused the request")
        self.requests.append(request)

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Return the scripted probe state for an attempt.

        Args:
            attempt: Attempt observed.

        Returns:
            Scripted state, UNKNOWN by default.
        """
        return self.probes.get((attempt.task_key, attempt.attempt_id), ProbeState.UNKNOWN)


def _graph(*, max_attempts: int = 1, params: dict[str, Any] | None = None) -> TaskGraph:
    """Build a one-task graph with an explicit resource request.

    Args:
        max_attempts: Attempt budget of the task.
        params: Task parameters; defaults to a small mapping.

    Returns:
        Validated graph.
    """
    return TaskGraph(
        [
            TaskSpec(
                task_id="ingest",
                kind=TaskKind.INGEST,
                resources=ResourceRequest(cpus=2, memory_bytes=GIB, scratch_bytes=GIB),
                expected_wall_seconds=60,
                retry=RetryPolicy(max_attempts=max_attempts),
                params=params if params is not None else {"source": "bars", "rows": 10},
            )
        ]
    )


def _attempt(root: Path, graph: TaskGraph, attempt_id: str = "a001") -> AttemptSpec:
    """Build the attempt identity the controller would hand to a launcher.

    Args:
        root: Run directory.
        graph: Graph owning the task.
        attempt_id: Attempt identifier.

    Returns:
        Attempt specification with its directory created.
    """
    key = graph.key_for("ingest")
    attempt_dir = root / "attempts" / key / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)
    return AttemptSpec(key, "ingest", attempt_id, 1, attempt_dir)


def _controller(root: Path, graph: TaskGraph, sink: RecordingSink) -> TaskController:
    """Bind a controller to the dispatch adapter over a recording sink.

    Args:
        root: Run directory.
        graph: Graph to run.
        sink: Sink receiving requests.

    Returns:
        Controller with a four-CPU allocation.
    """
    capacity = ResourceRequest(cpus=4, memory_bytes=64 * GIB, scratch_bytes=4 * GIB)
    return TaskController(
        graph,
        root,
        DispatchLauncher(sink),
        capacity=capacity,
        clock=Clock(),
        owner="dispatch-test",
    )


def test_request_describes_the_attempt_and_serializes_to_json(tmp_path: Path) -> None:
    """The request carries identity, resources, wall time and parameters."""
    graph = _graph()
    attempt = _attempt(tmp_path, graph)
    request = build_request(attempt, graph.nodes[attempt.task_key])

    payload = json.loads(json.dumps(request.to_payload()))

    assert payload["task_key"] == attempt.task_key
    assert payload["task_id"] == "ingest"
    assert payload["attempt_id"] == "a001"
    assert payload["attempt_number"] == 1
    assert payload["attempt_dir"] == str(attempt.attempt_dir)
    assert payload["kind"] == "ingest"
    assert payload["resources"] == {
        "cpus": 2,
        "memory_bytes": GIB,
        "gpus": 0,
        "gpu_memory_bytes": 0,
        "scratch_bytes": GIB,
    }
    assert payload["expected_wall_seconds"] == 60
    assert payload["params"] == {"source": "bars", "rows": 10}


@pytest.mark.parametrize("mismatch", ["node", "directory"])
def test_attempt_for_another_node_or_directory_is_refused(tmp_path: Path, mismatch: str) -> None:
    """An attempt must name the node it runs and publish in its own directory.

    Args:
        tmp_path: Temporary run directory.
        mismatch: Which identity is wrong: the node key or the directory.
    """
    graph = _graph()
    attempt = _attempt(tmp_path, graph)
    if mismatch == "node":
        attempt = AttemptSpec("other-key", "ingest", "a001", 1, attempt.attempt_dir)
    else:
        attempt = AttemptSpec(attempt.task_key, "ingest", "a002", 1, attempt.attempt_dir)

    with pytest.raises(DagError):
        build_request(attempt, graph.nodes[graph.key_for("ingest")])


def test_adapter_submits_once_and_starts_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The controller dispatches through the sink, and no subprocess is created.

    Args:
        tmp_path: Temporary run directory.
        monkeypatch: Pytest monkeypatch fixture.
    """

    def refuse_process(*_args: object, **_kwargs: object) -> None:
        """Fail the test if anything tries to start a process.

        Args:
            *_args: Ignored positional arguments.
            **_kwargs: Ignored keyword arguments.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("the dispatch adapter must not start a process")

    monkeypatch.setattr(subprocess, "Popen", refuse_process)
    monkeypatch.setattr(subprocess, "run", refuse_process)
    graph = _graph()
    sink = RecordingSink()
    controller = _controller(tmp_path, graph, sink)

    report = controller.step()

    assert report.launched == ("ingest",)
    assert [request.attempt_id for request in sink.requests] == ["a001"]
    assert sink.requests[0].attempt_dir == tmp_path / "attempts" / graph.key_for("ingest") / "a001"


def test_committed_attempt_completes_the_node_through_the_sink(tmp_path: Path) -> None:
    """A worker commit observed after dispatch marks the node succeeded.

    Args:
        tmp_path: Temporary run directory.
    """
    graph = _graph()
    sink = RecordingSink()
    controller = _controller(tmp_path, graph, sink)
    controller.step()
    attempt_dir = tmp_path / "attempts" / graph.key_for("ingest") / "a001"
    (attempt_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (attempt_dir / "outputs" / "bars.bin").write_text("bars", encoding="utf-8")
    publish_attempt(
        attempt_dir,
        task_key=graph.key_for("ingest"),
        attempt_id="a001",
        outputs={"bars": "outputs/bars.bin"},
        outcome=ScientificOutcome.COMPLETED,
    )

    report = controller.step()

    assert report.succeeded == ("ingest",)
    assert controller.state.nodes[graph.key_for("ingest")].status is TaskStatus.SUCCEEDED
    controller.close()


def test_refused_submission_is_retried_only_within_the_policy(tmp_path: Path) -> None:
    """A refused submission interrupts the attempt; the retry follows the attempt budget.

    Args:
        tmp_path: Temporary run directory.
    """
    graph = _graph(max_attempts=2)
    sink = RecordingSink(refuse=1)
    controller = _controller(tmp_path, graph, sink)

    first = controller.step()
    second = controller.step()

    assert first.interrupted == ("ingest",)
    assert second.launched == ("ingest",)
    assert [request.attempt_id for request in sink.requests] == ["a002"]
    controller.close()


def test_refused_submission_exhausts_the_budget_without_extra_launches(tmp_path: Path) -> None:
    """With a one-attempt budget, a refusal fails the node and nothing else is sent.

    Args:
        tmp_path: Temporary run directory.
    """
    graph = _graph(max_attempts=1)
    sink = RecordingSink(refuse=5)
    controller = _controller(tmp_path, graph, sink)

    report = controller.step()
    follow_up = controller.step()

    assert report.failed == ("ingest",)
    assert follow_up.launched == ()
    assert sink.requests == []
    controller.close()


def test_probe_is_answered_by_the_sink(tmp_path: Path) -> None:
    """The launcher reports exactly the liveness the sink knows for an attempt.

    Args:
        tmp_path: Temporary run directory.
    """
    graph = _graph()
    sink = RecordingSink()
    sink.probes[(graph.key_for("ingest"), "a001")] = ProbeState.EXITED
    launcher = DispatchLauncher(sink)
    attempt = _attempt(tmp_path, graph)

    assert launcher.probe(attempt) is ProbeState.EXITED
    assert DispatchLauncher(RecordingSink()).probe(attempt) is ProbeState.UNKNOWN
