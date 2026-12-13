"""Process and cgroup sampler helpers: unparented processes, unreadable cgroup proc table, and job-level files."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from compute.slurm import resources


def test_read_process_table_skips_entries_without_a_parent_or_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = tmp_path / "proc"
    (proc / "1").mkdir(parents=True)
    (proc / "1" / "status").write_text("Name:\tinit\nPPid:\t0\n", encoding="utf-8")
    (proc / "2").mkdir()
    (proc / "2" / "status").write_text("Name:\tkthread\n", encoding="utf-8")
    (proc / "3").mkdir()
    (proc / "self").mkdir()
    real_path = Path

    def factory(*args: str) -> Path:
        path = real_path(*args)
        return proc if str(path) == "/proc" else path

    monkeypatch.setattr(resources, "pathlib", SimpleNamespace(Path=factory))

    assert resources.read_process_table() == {1: 0}


def test_cgroup_file_uses_the_mount_root_when_the_process_cgroup_is_unreadable(
    tmp_path: Path,
) -> None:
    cgroup_root = tmp_path / "cgroup"
    cgroup_root.mkdir()
    (cgroup_root / "memory.max").write_text("1024\n", encoding="utf-8")

    found = resources.cgroup_file(
        "memory.max",
        proc_cgroup=tmp_path / "missing-self-cgroup",
        cgroup_root=cgroup_root,
    )

    assert found == cgroup_root / "memory.max"


def _step_cgroup(tmp_path: Path) -> tuple[Path, Path, Path]:
    cgroup_root = tmp_path / "cgroup"
    step = cgroup_root / "job_1" / "step_0"
    step.mkdir(parents=True)
    (step / "memory.current").write_text("1\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job_1/step_0\n", encoding="utf-8")
    return proc_cgroup, cgroup_root, step / "memory.current"


def test_allocation_file_falls_back_to_the_step_file_without_a_job_file(tmp_path: Path) -> None:
    proc_cgroup, cgroup_root, step_file = _step_cgroup(tmp_path)

    found = resources.allocation_cgroup_file(
        "memory.current", proc_cgroup=proc_cgroup, cgroup_root=cgroup_root
    )

    assert found == step_file


def test_allocation_file_prefers_the_job_level_counter(tmp_path: Path) -> None:
    proc_cgroup, cgroup_root, _step_file = _step_cgroup(tmp_path)
    job_file = cgroup_root / "job_1" / "memory.current"
    job_file.write_text("77\n", encoding="utf-8")

    found = resources.allocation_cgroup_file(
        "memory.current", proc_cgroup=proc_cgroup, cgroup_root=cgroup_root
    )

    assert found == job_file
