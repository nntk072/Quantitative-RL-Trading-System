"""Controller acceptance: DAG dispatch, retry policy, crash recovery, duplicate completion, resume, dry resolve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from compute.slurm.admission import ResourceRequest
from experiments.runs import task_controller as tc
from experiments.runs.task_commit import (
    AttemptCommit,
    CommitConflictError,
    publish_attempt,
    publish_failure,
)
from experiments.runs.task_controller import (
    AttemptSpec,
    ProbeState,
    TaskController,
    resolve_plan,
)
from experiments.runs.task_graph import (
    GIB,
    DagError,
    RetryPolicy,
    TaskGraph,
    TaskKind,
    TaskNode,
    TaskSpec,
)
from experiments.runs.task_state import (
    FrozenDesignMismatchError,
    ScientificOutcome,
    TaskStatus,
)


class Clock:
    """Controllable epoch-seconds source."""

    def __init__(self, now: float = 1000.0) -> None:
        """Start at the given time.

        Args:
            now: Initial epoch seconds.
        """
        self.now = now

    def __call__(self) -> float:
        """Return the current time.

        Returns:
            Epoch seconds.
        """
        return self.now


class FakeLauncher:
    """Records launches and reports scripted probe states; never starts a process."""

    def __init__(self) -> None:
        """Start with no launches and every probe unknown."""
        self.launched: list[AttemptSpec] = []
        self.probes: dict[tuple[str, str], ProbeState] = {}
        self.fail_next: Exception | None = None

    def launch(self, attempt: AttemptSpec, node: TaskNode) -> None:
        """Record a launch, or raise the scripted ``fail_next`` error once.

        Args:
            attempt: Attempt being launched.
            node: Node being launched.

        Raises:
            Exception: The scripted launch failure, when one was set.
        """
        del node
        if self.fail_next is not None:
            failure, self.fail_next = self.fail_next, None
            raise failure
        self.launched.append(attempt)

    def probe(self, attempt: AttemptSpec) -> ProbeState:
        """Return the scripted probe state for an attempt.

        Args:
            attempt: Attempt observed.

        Returns:
            Scripted state, UNKNOWN by default.
        """
        return self.probes.get((attempt.task_key, attempt.attempt_id), ProbeState.UNKNOWN)


def _task(
    task_id: str,
    *,
    kind: TaskKind = TaskKind.INGEST,
    depends_on: tuple[str, ...] = (),
    required_inputs: tuple[str, ...] = (),
    cpus: int = 1,
    gpus: int = 0,
    max_attempts: int = 1,
    params: dict[str, Any] | None = None,
    input_digests: dict[str, str] | None = None,
) -> TaskSpec:
    """Build a task spec with a small, explicit resource request.

    Args:
        task_id: Task identifier.
        kind: Node kind.
        depends_on: Dependency identifiers.
        required_inputs: Required logical outputs.
        cpus: CPUs requested.
        gpus: GPUs requested.
        max_attempts: Attempt budget.
        params: Parameters; defaults to the task identifier.
        input_digests: Declared input digests; empty by default.

    Returns:
        Task spec.
    """
    resources = ResourceRequest(
        cpus=cpus, memory_bytes=GIB, gpus=gpus, gpu_memory_bytes=GIB if gpus else 0
    )
    return TaskSpec(
        task_id=task_id,
        kind=kind,
        resources=resources,
        expected_wall_seconds=120,
        depends_on=depends_on,
        required_inputs=required_inputs,
        retry=RetryPolicy(
            max_attempts=max_attempts, allow_accelerator_retry=bool(gpus) and max_attempts > 1
        ),
        params=params if params is not None else {"name": task_id},
        input_digests=input_digests or {},
    )


def _controller(
    graph: TaskGraph,
    root: Path,
    launcher: FakeLauncher,
    clock: Clock,
    *,
    cpus: int = 4,
    gpus: int = 0,
    ttl: float = 600.0,
    owner: str = "test-controller",
) -> TaskController:
    """Create a controller bound to a fake allocation.

    Args:
        graph: Graph to run.
        root: Run directory.
        launcher: Fake launcher.
        clock: Controllable clock.
        cpus: Allocation CPUs.
        gpus: Allocation GPUs.
        ttl: Lease TTL seconds.
        owner: Controller identifier.

    Returns:
        Controller instance.
    """
    capacity = ResourceRequest(
        cpus=cpus, memory_bytes=64 * GIB, gpus=gpus, gpu_memory_bytes=80 * GIB if gpus else 0
    )
    return TaskController(
        graph,
        root,
        launcher,
        capacity=capacity,
        clock=clock,
        lease_ttl_seconds=ttl,
        owner=owner,
    )


def _worker_commit(
    root: Path,
    graph: TaskGraph,
    task_id: str,
    attempt_id: str,
    *,
    outputs: tuple[str, ...] = ("bars",),
    payload: str = "v1",
    outcome: ScientificOutcome = ScientificOutcome.COMPLETED,
) -> AttemptCommit:
    """Act as a worker: write outputs into the attempt directory, then publish.

    Args:
        root: Run directory.
        graph: Graph that owns the task.
        task_id: Task identifier.
        attempt_id: Attempt identifier.
        outputs: Logical output names to write.
        payload: Content written into each output.
        outcome: Scientific outcome to declare.

    Returns:
        Verified commit.
    """
    key = graph.key_for(task_id)
    attempt_dir = root / "attempts" / key / attempt_id
    (attempt_dir / "outputs").mkdir(parents=True, exist_ok=True)
    for name in outputs:
        (attempt_dir / "outputs" / f"{name}.bin").write_text(f"{name}-{payload}", encoding="utf-8")
    return publish_attempt(
        attempt_dir,
        task_key=key,
        attempt_id=attempt_id,
        outputs={name: f"outputs/{name}.bin" for name in outputs},
        outcome=outcome,
    )


def _set_probe(
    launcher: FakeLauncher, graph: TaskGraph, task_id: str, attempt_id: str, state: ProbeState
) -> None:
    """Script the probe result of one attempt.

    Args:
        launcher: Fake launcher.
        graph: Graph that owns the task.
        task_id: Task identifier.
        attempt_id: Attempt identifier.
        state: Probe state to report.
    """
    launcher.probes[(graph.key_for(task_id), attempt_id)] = state


def _status(controller: TaskController, graph: TaskGraph, task_id: str) -> TaskStatus:
    """Return the engineering status of a task identifier.

    Args:
        controller: Controller with loaded state.
        graph: Graph that owns the task.
        task_id: Task identifier.

    Returns:
        Node status.
    """
    return controller.state.nodes[graph.key_for(task_id)].status


def test_oversized_and_gpu_requests_are_refused_before_any_launch(tmp_path: Path) -> None:
    clock = Clock()
    launcher = FakeLauncher()
    gpu_graph = TaskGraph([_task("train", kind=TaskKind.TRAIN, gpus=1)])
    wide_graph = TaskGraph([_task("wide", cpus=64)])

    with pytest.raises(DagError, match="train requests more resources"):
        _controller(gpu_graph, tmp_path / "gpu", launcher, clock, gpus=0)
    with pytest.raises(DagError, match="wide requests more resources"):
        _controller(wide_graph, tmp_path / "wide", launcher, clock, cpus=8)
    assert launcher.launched == []


def test_independent_tasks_run_in_parallel_within_capacity(tmp_path: Path) -> None:
    graph = TaskGraph([_task("a"), _task("b"), _task("c")])
    launcher = FakeLauncher()
    controller = _controller(graph, tmp_path, launcher, Clock(), cpus=2)

    with controller:
        first = controller.step()
        assert first.launched == ("a", "b")
        assert first.waiting == ("c",)
        _worker_commit(tmp_path, graph, "a", "a001")
        _worker_commit(tmp_path, graph, "b", "a001")
        second = controller.step()
        assert second.succeeded == ("a", "b")
        assert second.launched == ("c",)
        _worker_commit(tmp_path, graph, "c", "a001")
        controller.step()

    assert all(_status_of(tmp_path, graph, t) is TaskStatus.SUCCEEDED for t in "abc")
    assert [spec.task_id for spec in launcher.launched] == ["a", "b", "c"]


def _status_of(root: Path, graph: TaskGraph, task_id: str) -> TaskStatus:
    """Read a task status from the persisted run state.

    Args:
        root: Run directory.
        graph: Graph that owns the task.
        task_id: Task identifier.

    Returns:
        Persisted status.
    """
    document = json.loads((root / "run_state.json").read_text(encoding="utf-8"))
    return TaskStatus(document["nodes"][graph.key_for(task_id)]["status"])


def test_dependency_failure_blocks_downstream_and_spares_independent_branch(tmp_path: Path) -> None:
    graph = TaskGraph(
        [
            _task("ingest_a"),
            _task("validate_a", kind=TaskKind.VALIDATE_DATA, depends_on=("ingest_a",)),
            _task("build_a", kind=TaskKind.BUILD_FEATURES, depends_on=("validate_a",)),
            _task("train_a", kind=TaskKind.TRAIN, depends_on=("build_a",)),
            _task("ingest_b"),
            _task("build_b", kind=TaskKind.BUILD_FEATURES, depends_on=("ingest_b",)),
        ]
    )
    launcher = FakeLauncher()
    controller = _controller(graph, tmp_path, launcher, Clock())

    with controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest_a", "a001")
        _worker_commit(tmp_path, graph, "ingest_b", "a001")
        controller.step()
        _worker_commit(tmp_path, graph, "build_b", "a001")
        _worker_failure(tmp_path, graph, "validate_a", "bad bars")
        report = controller.step()

        assert report.failed == ("validate_a",)
        assert _status(controller, graph, "build_a") is TaskStatus.BLOCKED
        assert _status(controller, graph, "train_a") is TaskStatus.BLOCKED
        assert "validate_a" in (controller.state.nodes[graph.key_for("build_a")].reason or "")
        assert _status(controller, graph, "build_b") is TaskStatus.SUCCEEDED
    launched = {spec.task_id for spec in launcher.launched}
    assert "build_a" not in launched
    assert "train_a" not in launched


def _worker_failure(root: Path, graph: TaskGraph, task_id: str, reason: str) -> None:
    """Act as a worker that reports a non-retryable engineering failure.

    Args:
        root: Run directory.
        graph: Graph that owns the task.
        task_id: Task identifier.
        reason: Failure reason recorded in the marker.
    """
    key = graph.key_for(task_id)
    attempt_dir = root / "attempts" / key / "a001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    publish_failure(attempt_dir, task_key=key, attempt_id="a001", reason=reason)


def test_breached_evaluation_is_a_success_and_dependents_still_run(tmp_path: Path) -> None:
    graph = TaskGraph(
        [
            _task("train"),
            _task("evaluate", kind=TaskKind.EVALUATE, depends_on=("train",)),
            _task("analyze", kind=TaskKind.ANALYZE, depends_on=("evaluate",)),
        ]
    )
    launcher = FakeLauncher()
    controller = _controller(graph, tmp_path, launcher, Clock())

    with controller:
        controller.step()
        _worker_commit(tmp_path, graph, "train", "a001")
        controller.step()
        _worker_commit(tmp_path, graph, "evaluate", "a001", outcome=ScientificOutcome.BREACHED)
        report = controller.step()
        evaluate = controller.state.nodes[graph.key_for("evaluate")]

    assert report.launched == ("analyze",)
    assert evaluate.status is TaskStatus.SUCCEEDED
    assert evaluate.scientific_outcome is ScientificOutcome.BREACHED


def test_interrupted_cpu_attempt_is_retried_then_fails_when_budget_is_spent(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    launcher = FakeLauncher()
    controller = _controller(graph, tmp_path, launcher, Clock())

    with controller:
        controller.step()
        _set_probe(launcher, graph, "ingest", "a001", ProbeState.EXITED)
        retry = controller.step()
        assert retry.interrupted == ("ingest",)
        assert retry.launched == ("ingest",)
        _set_probe(launcher, graph, "ingest", "a002", ProbeState.EXITED)
        final = controller.step()

    assert final.failed == ("ingest",)
    assert [attempt.attempt_id for attempt in launcher.launched] == ["a001", "a002"]
    assert _status(controller, graph, "ingest") is TaskStatus.FAILED


def test_gpu_interruption_is_never_retried_without_policy(tmp_path: Path) -> None:
    graph = TaskGraph([_task("train", kind=TaskKind.TRAIN, gpus=1)])
    launcher = FakeLauncher()
    controller = _controller(graph, tmp_path, launcher, Clock(), gpus=1)

    with controller:
        controller.step()
        _set_probe(launcher, graph, "train", "a001", ProbeState.EXITED)
        report = controller.step()

    assert report.failed == ("train",)
    assert len(launcher.launched) == 1
    assert "retry budget exhausted" in (controller.state.nodes[graph.key_for("train")].reason or "")


def test_heartbeat_renews_the_lease_while_the_attempt_is_observed_alive(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    launcher = FakeLauncher()
    clock = Clock(1000.0)
    controller = _controller(graph, tmp_path, launcher, clock, ttl=600.0)

    with controller:
        controller.step()
        _set_probe(launcher, graph, "ingest", "a001", ProbeState.RUNNING)
        clock.now = 1500.0
        controller.step()
        lease = controller.state.nodes[graph.key_for("ingest")].lease
        assert lease is not None
        assert lease.heartbeat_at == 1500.0
        clock.now = 1900.0
        controller.step()

    assert _status_of(tmp_path, graph, "ingest") is TaskStatus.RUNNING
    assert len(launcher.launched) == 1


def test_time_budget_holds_back_tasks_that_cannot_finish_before_the_deadline(
    tmp_path: Path,
) -> None:
    graph = TaskGraph([_task("ingest")])
    launcher = FakeLauncher()
    tight = TaskController(
        graph,
        tmp_path / "tight",
        launcher,
        capacity=ResourceRequest(cpus=4, memory_bytes=64 * GIB),
        clock=Clock(1000.0),
        deadline=1100.0,
    )
    with tight:
        report = tight.step()

    assert report.waiting == ("ingest",)
    assert report.launched == ()
    assert launcher.launched == []

    launcher = FakeLauncher()
    roomy = TaskController(
        graph,
        tmp_path / "roomy",
        launcher,
        capacity=ResourceRequest(cpus=4, memory_bytes=64 * GIB),
        clock=Clock(1000.0),
        deadline=1120.0,
    )
    with roomy:
        assert roomy.step().launched == ("ingest",)


def test_crash_waits_for_lease_expiry_then_relaunches_within_policy(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    first = _controller(graph, tmp_path, FakeLauncher(), Clock(1000.0), ttl=100.0, owner="one")
    with first:
        first.step()

    restarted = FakeLauncher()
    clock = Clock(1050.0)
    second = _controller(graph, tmp_path, restarted, clock, ttl=100.0, owner="two")
    with second:
        quiet = second.step()
        assert quiet.launched == () and quiet.interrupted == ()
        clock.now = 1200.0
        recovered = second.step()

    assert recovered.interrupted == ("ingest",)
    assert [attempt.attempt_id for attempt in restarted.launched] == ["a002"]


def test_commit_landed_before_the_controller_recorded_it_is_adopted_not_relaunched(
    tmp_path: Path,
) -> None:
    graph = TaskGraph([_task("ingest")])
    first = _controller(graph, tmp_path, FakeLauncher(), Clock(1000.0))
    with first:
        first.step()
    _worker_commit(tmp_path, graph, "ingest", "a001")

    launcher = FakeLauncher()
    with _controller(graph, tmp_path, launcher, Clock(1010.0)) as second:
        report = second.step()

    assert report.succeeded == ("ingest",)
    assert launcher.launched == []


def test_late_commit_from_an_interrupted_attempt_supersedes_the_running_retry(
    tmp_path: Path,
) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    first = _controller(graph, tmp_path, FakeLauncher(), Clock(1000.0), ttl=100.0)
    with first:
        first.step()

    launcher = FakeLauncher()
    with _controller(graph, tmp_path, launcher, Clock(1500.0), ttl=100.0) as second:
        retried = second.step()
        _worker_commit(tmp_path, graph, "ingest", "a001")
        report = second.step()

    node = _state_node(tmp_path, graph, "ingest")
    statuses = {record["attempt_id"]: record["status"] for record in node["attempts"]}
    assert retried.launched == ("ingest",)
    assert report.succeeded == ("ingest",)
    assert node["committed_attempt"] == "a001"
    assert statuses == {"a001": "succeeded", "a002": "interrupted"}


def test_partial_attempt_is_kept_as_evidence_and_the_task_is_retried(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    first = _controller(graph, tmp_path, FakeLauncher(), Clock(1000.0), ttl=100.0)
    with first:
        first.step()
    partial = tmp_path / "attempts" / graph.key_for("ingest") / "a001"
    (partial / "manifest.json").write_text('{"truncated": ', encoding="utf-8")

    launcher = FakeLauncher()
    with _controller(graph, tmp_path, launcher, Clock(1500.0), ttl=100.0) as second:
        second.step()
        _worker_commit(tmp_path, graph, "ingest", "a002")
        final = second.step()

    assert (partial / "manifest.json").exists()
    assert [attempt.attempt_id for attempt in launcher.launched] == ["a002"]
    assert final.succeeded == ("ingest",)
    committed = _state_node(tmp_path, graph, "ingest")
    assert committed["committed_attempt"] == "a002"


def _state_node(root: Path, graph: TaskGraph, task_id: str) -> dict[str, Any]:
    """Read one node from the persisted run state file.

    Args:
        root: Run directory.
        graph: Graph that owns the task.
        task_id: Task identifier.

    Returns:
        Serialized node mapping.
    """
    document = json.loads((root / "run_state.json").read_text(encoding="utf-8"))
    return dict(document["nodes"][graph.key_for(task_id)])


def test_duplicate_identical_completion_is_accepted_once(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest")])
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001")
        _worker_commit(tmp_path, graph, "ingest", "a002")
        report = controller.step()

    node = _state_node(tmp_path, graph, "ingest")
    assert report.succeeded == ("ingest",)
    assert node["committed_attempt"] == "a001"
    assert node["duplicate_attempts"] == ["a002"]


def test_conflicting_completions_fail_closed(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest")])
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001", payload="v1")
        _worker_commit(tmp_path, graph, "ingest", "a002", payload="v2")
        report = controller.step()

    assert report.failed == ("ingest",)
    assert "conflicting completions" in str(_state_node(tmp_path, graph, "ingest")["reason"])


def test_worker_cannot_overwrite_a_committed_result(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest")])
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001", payload="v1")
        with pytest.raises(CommitConflictError):
            _worker_commit(tmp_path, graph, "ingest", "a001", payload="v2")


def test_missing_required_input_blocks_the_consumer(tmp_path: Path) -> None:
    graph = TaskGraph(
        [
            _task("ingest"),
            _task(
                "train", kind=TaskKind.TRAIN, depends_on=("ingest",), required_inputs=("features",)
            ),
        ]
    )
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001", outputs=("bars",))
        report = controller.step()

    assert report.blocked == ("train",)
    assert "missing required input(s): features" in str(
        _state_node(tmp_path, graph, "train")["reason"]
    )


def test_transient_io_launch_failure_is_an_interruption_under_policy(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=2)])
    launcher = FakeLauncher()
    launcher.fail_next = OSError("scheduler unreachable")
    with _controller(graph, tmp_path, launcher, Clock()) as controller:
        first = controller.step()
        second = controller.step()

    assert first.interrupted == ("ingest",)
    assert first.launched == ()
    assert second.launched == ("ingest",)


def test_refused_launch_that_is_not_transient_fails_without_retry(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", max_attempts=3)])
    launcher = FakeLauncher()
    launcher.fail_next = RuntimeError("invalid resource request")
    with _controller(graph, tmp_path, launcher, Clock()) as controller:
        report = controller.step()
        later = controller.step()

    assert report.failed == ("ingest",)
    assert later.launched == ()
    assert _status(controller, graph, "ingest") is TaskStatus.FAILED


def test_shared_arm_is_launched_once_and_reported_for_each_membership(tmp_path: Path) -> None:
    params = {"variant": "shared", "seed": 42}
    graph = TaskGraph(
        [
            _task("ingest"),
            _task("control_train", kind=TaskKind.TRAIN, depends_on=("ingest",), params=params),
            _task("history_train", kind=TaskKind.TRAIN, depends_on=("ingest",), params=params),
        ]
    )
    launcher = FakeLauncher()
    with _controller(graph, tmp_path, launcher, Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001")
        controller.step()
        _worker_commit(tmp_path, graph, "control_train", "a001")
        report = controller.step()

    trains = [spec for spec in launcher.launched if spec.task_id == "control_train"]
    assert len(trains) == 1
    assert report.succeeded == ("control_train",)
    assert graph.key_for("history_train") == graph.key_for("control_train")
    assert (
        resolve_plan(graph, ResourceRequest(cpus=4, memory_bytes=GIB))["deduplicated_task_count"]
        == 1
    )


def test_resume_reuses_succeeded_work_and_refuses_a_changed_frozen_graph(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", params={"seed": 1})])
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001")
        controller.step()
    before = (tmp_path / "run_state.json").read_text(encoding="utf-8")

    launcher = FakeLauncher()
    with _controller(graph, tmp_path, launcher, Clock(2000.0)) as resumed:
        report = resumed.step()
    assert report.launched == ()
    assert launcher.launched == []
    assert (tmp_path / "run_state.json").read_text(encoding="utf-8") == before

    changed = TaskGraph([_task("ingest", params={"seed": 2})])
    with pytest.raises(FrozenDesignMismatchError):
        _controller(changed, tmp_path, FakeLauncher(), Clock()).load()


def test_only_one_controller_may_hold_a_run(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest")])
    holder = _controller(graph, tmp_path, FakeLauncher(), Clock())
    intruder = _controller(graph, tmp_path, FakeLauncher(), Clock())

    holder.load()
    with pytest.raises(DagError, match="another controller holds"):
        intruder.load()
    holder.close()
    intruder.load()
    intruder.close()


def test_state_is_written_before_launch_so_a_crash_leaves_a_visible_lease(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest")])
    seen: dict[str, Any] = {}

    class CrashingLauncher(FakeLauncher):
        def launch(self, attempt: AttemptSpec, node: TaskNode) -> None:
            seen["document"] = json.loads((tmp_path / "run_state.json").read_text(encoding="utf-8"))
            raise SystemExit("simulated crash after launch")

    with (
        _controller(graph, tmp_path, CrashingLauncher(), Clock(), owner="crash-test") as controller,
        pytest.raises(SystemExit),
    ):
        controller.step()
    node = seen["document"]["nodes"][graph.key_for("ingest")]

    assert node["status"] == "running"
    assert node["lease"]["owner"] == "crash-test"


def _resolve_graph_file(path: Path, tasks: list[dict[str, Any]]) -> Path:
    """Write a graph document for the dry-resolve command.

    Args:
        path: Destination file.
        tasks: Task mappings.

    Returns:
        Written path.
    """
    path.write_text(json.dumps({"schema_version": 1, "tasks": tasks}), encoding="utf-8")
    return path


def test_dry_resolve_describes_the_schedule_without_launching(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph_file = _resolve_graph_file(
        tmp_path / "graph.json",
        [
            {"id": "ingest", "kind": "ingest", "expected_wall_seconds": 100},
            {
                "id": "train",
                "kind": "train",
                "depends_on": ["ingest"],
                "expected_wall_seconds": 3600,
                "resources": {"cpus": 8, "memory_gib": 32, "gpus": 1, "gpu_memory_gib": 8},
            },
        ],
    )

    status = tc.main(
        [
            "resolve",
            "--graph",
            str(graph_file),
            "--cpus",
            "16",
            "--memory-gib",
            "64",
            "--gpus",
            "1",
            "--gpu-memory-gib",
            "80",
        ]
    )
    plan = json.loads(capsys.readouterr().out)

    assert status == 0
    assert plan["slurm_launches"] == 0
    assert plan["first_wave_launch"] == ["ingest"]
    assert plan["critical_path_wall_seconds"] == 3700
    assert [task["wave"] for task in plan["tasks"]] == [0, 1]


def test_dry_resolve_refuses_oversized_and_malformed_graphs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gpu_file = _resolve_graph_file(
        tmp_path / "gpu.json",
        [{"id": "train", "kind": "train", "resources": {"gpus": 1}}],
    )
    assert tc.main(["resolve", "--graph", str(gpu_file), "--cpus", "4", "--memory-gib", "8"]) == 2
    assert "task graph rejected" in capsys.readouterr().out

    assert (
        tc.main(
            [
                "resolve",
                "--graph",
                str(tmp_path / "absent.json"),
                "--cpus",
                "1",
                "--memory-gib",
                "1",
            ]
        )
        == 2
    )
    capsys.readouterr()


def test_resolve_plan_refuses_a_task_without_a_device(tmp_path: Path) -> None:
    graph = TaskGraph([_task("train", kind=TaskKind.TRAIN, gpus=1)])

    with pytest.raises(DagError, match="requests more resources"):
        resolve_plan(graph, ResourceRequest(cpus=4, memory_bytes=GIB))


def test_a_changed_input_digest_refuses_the_resume_of_the_old_graph(tmp_path: Path) -> None:
    graph = TaskGraph([_task("ingest", input_digests={"data_schema": "a" * 64})])
    with _controller(graph, tmp_path, FakeLauncher(), Clock()) as controller:
        controller.step()
        _worker_commit(tmp_path, graph, "ingest", "a001")
        controller.step()

    changed = TaskGraph([_task("ingest", input_digests={"data_schema": "b" * 64})])
    with pytest.raises(FrozenDesignMismatchError):
        _controller(changed, tmp_path, FakeLauncher(), Clock(2000.0)).load()
