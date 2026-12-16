"""Worker manager coverage: memory usage fallback, and a queued request that vanishes before it is claimed."""

from __future__ import annotations

import subprocess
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


def test_launch_supports_rocr_visible_devices_and_strips_gpus_for_cpu_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[dict[str, str]] = []

    class _DummyProc:
        pass

    def fake_popen(
        argv: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        stdout: object,
        stderr: object,
        start_new_session: bool,
        preexec_fn: object,
    ) -> _DummyProc:
        captured.append(dict(env))
        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")

    gpu_payload = {
        "argv": ["python", "-V"],
        "cwd": str(tmp_path),
        "env": {},
        "cpu_ids": [0],
        "gpu_count": 1,
        "gpu_id": 1,
        "request_id": "req-gpu",
        "stdout_path": str(tmp_path / "gpu.log"),
    }
    worker_dispatch._launch(gpu_payload, tmp_path)
    assert captured[-1]["ROCR_VISIBLE_DEVICES"] == "1"
    assert "CUDA_VISIBLE_DEVICES" not in captured[-1]
    assert captured[-1]["GPU_ID"] == "1"

    cpu_payload = {
        "argv": ["python", "-V"],
        "cwd": str(tmp_path),
        "env": {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"},
        "cpu_ids": [0],
        "gpu_count": 0,
        "request_id": "req-cpu",
        "stdout_path": str(tmp_path / "cpu.log"),
    }
    worker_dispatch._launch(cpu_payload, tmp_path)
    assert "ROCR_VISIBLE_DEVICES" not in captured[-1]
    assert "CUDA_VISIBLE_DEVICES" not in captured[-1]
