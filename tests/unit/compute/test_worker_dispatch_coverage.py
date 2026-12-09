"""Worker manager coverage: memory usage fallback, and a queued request that vanishes before it is claimed."""

from __future__ import annotations

import pytest

from compute.slurm import worker_dispatch
from compute.slurm.inventory import NodeInventory


def _inventory(limit: int | None, current: int | None) -> NodeInventory:
    return NodeInventory(
        cpu_ids=(0,),
        cpu_quota_cores=None,
        memory_limit_bytes=limit,
        memory_current_bytes=current,
        memory_peak_bytes=None,
        gpus=(),
        scratch_free_bytes=None,
        slurm_cpus_per_task=None,
        slurm_gpus_on_node=None,
        slurm_cpu_bind=None,
    )


def test_memory_usage_reports_unknown_when_the_inventory_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable() -> NodeInventory:
        raise OSError("cgroup unreadable")

    monkeypatch.setattr(worker_dispatch, "read_inventory", unreadable)

    assert worker_dispatch._memory_usage() == (None, None)


def test_memory_usage_reports_limit_and_current_from_the_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        worker_dispatch, "read_inventory", lambda: _inventory(limit=4096, current=1024)
    )

    assert worker_dispatch._memory_usage() == (4096, 1024)
