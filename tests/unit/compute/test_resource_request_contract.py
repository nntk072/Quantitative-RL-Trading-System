"""ResourceRequest schema fields: dependency, expected wall time and checkpoint margin."""

from __future__ import annotations

from typing import Any

import pytest

from compute.slurm.admission import Grant, Headroom, ResourceAdmission, ResourceRequest
from compute.slurm.inventory import NodeInventory

GiB = 1024**3


def _inventory() -> NodeInventory:
    """Eight affinity cores, a 10 GiB cgroup limit with 3 GiB in use, and no GPUs."""
    return NodeInventory(
        cpu_ids=tuple(range(8)),
        cpu_quota_cores=None,
        memory_limit_bytes=10 * GiB,
        memory_current_bytes=3 * GiB,
        memory_peak_bytes=None,
        gpus=(),
        scratch_free_bytes=None,
        slurm_cpus_per_task=None,
        slurm_gpus_on_node=None,
        slurm_cpu_bind=None,
    )


def _grant(request: ResourceRequest) -> Grant:
    """Admit one request on a fresh node with a 1 GiB memory headroom."""
    return ResourceAdmission(_inventory(), Headroom(cpus=1, memory_bytes=GiB)).admit(request)


def test_new_fields_default_to_the_previous_request_shape() -> None:
    legacy = ResourceRequest(cpus=2, memory_bytes=GiB)

    assert legacy == ResourceRequest(
        cpus=2, memory_bytes=GiB, depends_on=(), expected_wall_time_s=None, checkpoint_margin_s=0
    )
    assert legacy.depends_on == ()
    assert legacy.expected_wall_time_s is None
    assert legacy.checkpoint_margin_s == 0


def test_dependency_and_timing_fields_do_not_change_what_admission_grants() -> None:
    plain = ResourceRequest(cpus=2, memory_bytes=GiB)
    annotated = ResourceRequest(
        cpus=2,
        memory_bytes=GiB,
        depends_on=("build_features",),
        expected_wall_time_s=3600,
        checkpoint_margin_s=300,
    )

    assert _grant(annotated) == _grant(plain)


def test_fields_round_trip_through_the_frozen_request() -> None:
    request = ResourceRequest(
        cpus=1,
        memory_bytes=1,
        depends_on=("ingest", "validate_data"),
        expected_wall_time_s=7200,
        checkpoint_margin_s=600,
    )

    assert request.depends_on == ("ingest", "validate_data")
    assert request.expected_wall_time_s == 7200
    assert request.checkpoint_margin_s == 600


@pytest.mark.parametrize(
    "depends_on",
    [
        ["ingest"],
        ("",),
        ("ingest", "ingest"),
        (None,),
    ],
)
def test_dependencies_must_be_a_tuple_of_unique_non_empty_identifiers(
    depends_on: Any,
) -> None:
    with pytest.raises(ValueError, match="dependencies"):
        ResourceRequest(cpus=1, memory_bytes=1, depends_on=depends_on)


@pytest.mark.parametrize("wall_time", [0, -1])
def test_expected_wall_time_must_be_at_least_one_second(wall_time: int) -> None:
    with pytest.raises(ValueError, match="wall time"):
        ResourceRequest(cpus=1, memory_bytes=1, expected_wall_time_s=wall_time)


def test_checkpoint_margin_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="checkpoint margin must be non-negative"):
        ResourceRequest(cpus=1, memory_bytes=1, checkpoint_margin_s=-1)


def test_checkpoint_margin_must_be_shorter_than_expected_wall_time() -> None:
    with pytest.raises(ValueError, match="shorter than the expected wall time"):
        ResourceRequest(cpus=1, memory_bytes=1, expected_wall_time_s=600, checkpoint_margin_s=600)


def test_checkpoint_margin_just_under_wall_time_is_accepted() -> None:
    request = ResourceRequest(
        cpus=1, memory_bytes=1, expected_wall_time_s=600, checkpoint_margin_s=599
    )

    assert request.checkpoint_margin_s == 599


def test_checkpoint_margin_without_wall_time_has_no_upper_bound() -> None:
    request = ResourceRequest(cpus=1, memory_bytes=1, checkpoint_margin_s=10**6)

    assert request.expected_wall_time_s is None
    assert request.checkpoint_margin_s == 10**6
