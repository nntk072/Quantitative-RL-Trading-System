"""Live resource inventory: cgroup guard for leaves outside the root, malformed cpu.max, and Slurm/scratch fields."""

from __future__ import annotations

from pathlib import Path

import pytest

from compute.slurm import inventory


def test_ancestor_values_ignores_a_leaf_outside_the_cgroup_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cgroup_root = tmp_path / "cgroup"
    cgroup_root.mkdir()
    outside = tmp_path / "elsewhere" / "memory.max"
    monkeypatch.setattr(inventory, "cgroup_file", lambda name, **_kwargs: outside)

    assert inventory._ancestor_values("memory.max", tmp_path / "proc", cgroup_root) == []


def _job_cgroup(tmp_path: Path, cpu_max: str | None) -> tuple[Path, Path]:
    cgroup_root = tmp_path / "cgroup"
    job = cgroup_root / "job"
    job.mkdir(parents=True)
    if cpu_max is not None:
        (job / "cpu.max").write_text(cpu_max, encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    return proc_cgroup, cgroup_root


def test_cpu_quota_rejects_a_value_with_extra_fields(tmp_path: Path) -> None:
    proc_cgroup, cgroup_root = _job_cgroup(tmp_path, "1 2 3\n")

    with pytest.raises(ValueError, match="malformed cpu.max value"):
        inventory._cpu_quota_cores(proc_cgroup, cgroup_root)


def test_cpu_quota_rejects_a_non_positive_quota(tmp_path: Path) -> None:
    proc_cgroup, cgroup_root = _job_cgroup(tmp_path, "0 100000\n")

    with pytest.raises(ValueError, match="quota and period must be positive"):
        inventory._cpu_quota_cores(proc_cgroup, cgroup_root)


def test_cpu_quota_reports_cores_and_skips_unlimited_levels(tmp_path: Path) -> None:
    proc_cgroup, cgroup_root = _job_cgroup(tmp_path, "200000 100000\n")
    assert inventory._cpu_quota_cores(proc_cgroup, cgroup_root) == 2.0

    unlimited_proc, unlimited_root = _job_cgroup(tmp_path / "unlimited", "max 100000\n")
    assert inventory._cpu_quota_cores(unlimited_proc, unlimited_root) is None


def test_read_inventory_refuses_a_zero_slurm_cpu_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SLURM_CPUS_PER_TASK must be positive"):
        inventory.read_inventory(
            proc_cgroup=tmp_path / "missing",
            cgroup_root=tmp_path / "cgroup",
            environ={"SLURM_CPUS_PER_TASK": "0"},
        )


def test_read_inventory_measures_scratch_space_by_default(tmp_path: Path) -> None:
    node = inventory.read_inventory(
        proc_cgroup=tmp_path / "missing",
        cgroup_root=tmp_path / "cgroup",
        environ={},
        scratch_path=tmp_path,
    )

    assert node.scratch_free_bytes is not None
    assert node.scratch_free_bytes > 0
