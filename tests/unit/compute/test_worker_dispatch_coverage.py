"""Worker manager coverage: memory usage fallback, and a queued request that vanishes before it is claimed."""

from __future__ import annotations

import json
import os
from pathlib import Path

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


class _VanishingRequestOs:
    """Delegates to ``os`` except that a pending request disappears when it is claimed."""

    def __init__(self, pending: Path) -> None:
        self._pending = pending
        self.vanished: list[Path] = []

    def __getattr__(self, name: str) -> object:
        return getattr(os, name)

    def replace(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        source = Path(src)
        if source.parent == self._pending:
            source.unlink()
            self.vanished.append(source)
            raise FileNotFoundError(f"request vanished before claim: {source}")
        os.replace(src, dst)


def test_manager_drops_a_request_that_vanishes_before_it_is_claimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = tmp_path / "queue"
    done_marker = tmp_path / "allocation.done"
    done_marker.write_text("done", encoding="utf-8")
    pending, _claimed, _results, _ready = worker_dispatch._paths(queue, "node1")
    pending.mkdir(parents=True)
    (pending / "req-1.json").write_text(
        json.dumps(
            {
                "request_id": "req-1",
                "node": "node1",
                "cpu_ids": [0],
                "gpu_count": 0,
                "gpu_id": None,
                "argv": ["true"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EXPERIMENT_RUN_WORKER_QUEUE", str(queue))
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURMD_NODENAME", "node1")
    monkeypatch.setenv("EXPERIMENT_RUN_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("EXPERIMENT_RUN_ALLOCATION_DONE_MARKER", str(done_marker))
    monkeypatch.setattr(
        worker_dispatch,
        "available_resources",
        lambda: {"memory_limit_bytes": None, "cpu_affinity": 1, "cpu_ids": [0]},
    )
    monkeypatch.setattr(worker_dispatch, "gpu_memory_inventory", lambda: [])
    fake_os = _VanishingRequestOs(pending)
    monkeypatch.setattr(worker_dispatch, "os", fake_os)

    assert worker_dispatch._manager() == 0
    assert fake_os.vanished == [pending / "req-1.json"]
