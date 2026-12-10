"""Task spec validation, cycle rejection and shared-arm deduplication."""

from __future__ import annotations

from typing import Any

import pytest

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_graph import (
    GIB,
    CycleError,
    DagError,
    DuplicateTaskError,
    RetryPolicy,
    TaskGraph,
    TaskKind,
    TaskSpec,
    UnknownDependencyError,
    task_graph_from_mapping,
)


def _cpu(task_id: str, **overrides: Any) -> TaskSpec:
    """Build a one-CPU task spec with optional overrides.

    Args:
        task_id: Task identifier.
        **overrides: Keyword arguments forwarded to ``TaskSpec``.

    Returns:
        Task spec.
    """
    values: dict[str, Any] = {
        "kind": TaskKind.INGEST,
        "resources": ResourceRequest(cpus=1, memory_bytes=GIB),
        "expected_wall_seconds": 60,
    }
    values.update(overrides)
    return TaskSpec(task_id=task_id, **values)


def test_self_dependency_and_duplicate_dependency_are_rejected() -> None:
    with pytest.raises(DagError, match="depends on itself"):
        _cpu("a", depends_on=("a",))
    with pytest.raises(DagError, match="duplicate dependency"):
        _cpu("b", depends_on=("a", "a"))


def test_unsafe_task_identifier_is_rejected() -> None:
    with pytest.raises(DagError, match="unsafe task identifier"):
        _cpu("../escape")


def test_three_node_cycle_is_rejected_with_its_path() -> None:
    specs = [
        _cpu("a", depends_on=("c",)),
        _cpu("b", depends_on=("a",)),
        _cpu("c", depends_on=("b",)),
    ]

    with pytest.raises(CycleError) as raised:
        TaskGraph(specs)

    assert set(raised.value.cycle[:-1]) == {"a", "b", "c"}
    assert raised.value.cycle[0] == raised.value.cycle[-1]
    assert "cycle" in str(raised.value)


def test_unknown_dependency_and_duplicate_identifier_are_rejected() -> None:
    with pytest.raises(UnknownDependencyError):
        TaskGraph([_cpu("a", depends_on=("missing",))])
    with pytest.raises(DuplicateTaskError):
        TaskGraph([_cpu("a"), _cpu("a")])


def test_identical_arms_resolve_to_one_node_with_every_membership() -> None:
    params = {"variant": "control", "seed": 42}
    graph = TaskGraph(
        [
            _cpu("control_train", kind=TaskKind.TRAIN, params=params),
            _cpu("history_train", kind=TaskKind.TRAIN, params=params),
        ]
    )
    reversed_graph = TaskGraph(
        [
            _cpu("history_train", kind=TaskKind.TRAIN, params=params),
            _cpu("control_train", kind=TaskKind.TRAIN, params=params),
        ]
    )

    assert len(graph.nodes) == 1
    (node,) = graph.nodes.values()
    assert node.aliases == ("control_train", "history_train")
    assert graph.key_for("history_train") == graph.key_for("control_train") == node.key
    assert graph.fingerprint == reversed_graph.fingerprint


def test_parameters_change_identity_but_resources_do_not() -> None:
    base = TaskGraph([_cpu("train", kind=TaskKind.TRAIN, params={"seed": 1})])
    other_seed = TaskGraph([_cpu("train", kind=TaskKind.TRAIN, params={"seed": 2})])
    other_resources = TaskGraph(
        [
            _cpu(
                "train",
                kind=TaskKind.TRAIN,
                params={"seed": 1},
                resources=ResourceRequest(cpus=8, memory_bytes=2 * GIB),
            )
        ]
    )

    assert base.fingerprint != other_seed.fingerprint
    assert base.fingerprint == other_resources.fingerprint


def test_shared_node_with_disagreeing_resources_is_refused() -> None:
    with pytest.raises(DagError, match="disagree"):
        TaskGraph(
            [
                _cpu("a", kind=TaskKind.TRAIN, params={"seed": 1}),
                _cpu(
                    "b",
                    kind=TaskKind.TRAIN,
                    params={"seed": 1},
                    resources=ResourceRequest(cpus=4, memory_bytes=GIB),
                ),
            ]
        )


def test_accelerator_retry_requires_explicit_policy() -> None:
    gpu = ResourceRequest(cpus=1, memory_bytes=GIB, gpus=1, gpu_memory_bytes=GIB)
    with pytest.raises(DagError, match="accelerator work may not be retried"):
        _cpu("train", kind=TaskKind.TRAIN, resources=gpu, retry=RetryPolicy(max_attempts=2))
    accepted = _cpu(
        "train",
        kind=TaskKind.TRAIN,
        resources=gpu,
        retry=RetryPolicy(max_attempts=2, allow_accelerator_retry=True),
    )
    assert accepted.retry.max_attempts == 2


def test_retry_budget_and_parameters_are_bounded_and_copied() -> None:
    with pytest.raises(DagError, match="between 1 and 3"):
        RetryPolicy(max_attempts=4)
    with pytest.raises(DagError, match="strict JSON"):
        _cpu("bad", params={"threshold": float("nan")})
    values: dict[str, Any] = {"seed": 7}
    spec = _cpu("ok", params=values)
    values["seed"] = 8

    assert spec.params["seed"] == 7


def test_mapping_builds_graph_and_rejects_unknown_fields() -> None:
    document = {
        "schema_version": 1,
        "tasks": [
            {
                "id": "ingest",
                "kind": "ingest",
                "resources": {"cpus": 2, "memory_gib": 4},
                "expected_wall_seconds": 60,
            },
            {
                "id": "train",
                "kind": "train",
                "depends_on": ["ingest"],
                "required_inputs": ["bars"],
                "resources": {"cpus": 8, "memory_gib": 32, "gpus": 1, "gpu_memory_gib": 8},
                "expected_wall_seconds": 3600,
            },
        ],
    }

    graph = task_graph_from_mapping(document)
    train = graph.nodes[graph.key_for("train")]

    assert train.spec.resources.memory_bytes == 32 * GIB
    assert train.dependencies == (graph.key_for("ingest"),)
    with pytest.raises(DagError, match="unknown fields: cpu"):
        task_graph_from_mapping(
            {"schema_version": 1, "tasks": [{"id": "x", "kind": "ingest", "resources": {"cpu": 1}}]}
        )
    with pytest.raises(DagError, match="unknown task kind"):
        task_graph_from_mapping({"schema_version": 1, "tasks": [{"id": "x", "kind": "magic"}]})
    with pytest.raises(DagError, match="schema_version"):
        task_graph_from_mapping({"schema_version": 2, "tasks": [{"id": "x", "kind": "ingest"}]})


def test_declared_input_digests_are_part_of_the_node_identity() -> None:
    plain = TaskSpec(
        task_id="train",
        kind=TaskKind.TRAIN,
        resources=_cpu("train").resources,
        expected_wall_seconds=60,
    )
    digest = "a" * 64
    with_inputs = TaskSpec(
        task_id="train",
        kind=TaskKind.TRAIN,
        resources=_cpu("train").resources,
        expected_wall_seconds=60,
        input_digests={"artifact_manifest": digest},
    )
    changed = TaskSpec(
        task_id="train",
        kind=TaskKind.TRAIN,
        resources=_cpu("train").resources,
        expected_wall_seconds=60,
        input_digests={"artifact_manifest": "b" * 64},
    )

    keys = {
        name: TaskGraph([spec]).key_for("train")
        for name, spec in (("plain", plain), ("inputs", with_inputs), ("changed", changed))
    }
    assert len(set(keys.values())) == 3
    assert TaskGraph([plain]).key_for("train") == TaskGraph([plain]).key_for("train")
    assert TaskGraph([with_inputs]).fingerprint != TaskGraph([changed]).fingerprint


def test_input_digests_must_be_sha256_hex_with_safe_names() -> None:
    with pytest.raises(DagError, match="64 lowercase hex"):
        TaskSpec(
            task_id="train",
            kind=TaskKind.TRAIN,
            resources=_cpu("train").resources,
            expected_wall_seconds=60,
            input_digests={"data_schema": "NOT-A-DIGEST"},
        )
    with pytest.raises(DagError, match="unsafe input digest name"):
        TaskSpec(
            task_id="train",
            kind=TaskKind.TRAIN,
            resources=_cpu("train").resources,
            expected_wall_seconds=60,
            input_digests={"../escape": "c" * 64},
        )


def test_input_digests_parse_from_the_yaml_mapping() -> None:
    graph = task_graph_from_mapping(
        {
            "schema_version": 1,
            "tasks": [
                {
                    "id": "train",
                    "kind": "train",
                    "expected_wall_seconds": 60,
                    "input_digests": {"data_schema": "d" * 64},
                }
            ],
        }
    )
    assert dict(graph.nodes[graph.key_for("train")].spec.input_digests) == {"data_schema": "d" * 64}
