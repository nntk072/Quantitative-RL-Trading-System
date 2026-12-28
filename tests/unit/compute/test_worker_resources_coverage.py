"""Worker resource probes: cgroup entries that escape the root, legacy memory limits, missing metadata, and nvidia-smi failure."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from compute.slurm import worker_resources


def _redirect_cgroup(monkeypatch: pytest.MonkeyPatch, root: Path, proc_cgroup: Path) -> None:
    """Point the hard-coded cgroup root and this process's cgroup file at fixture paths."""
    real_path = Path

    def factory(*args: str) -> Path:
        text = str(real_path(*args))
        if text == "/sys/fs/cgroup":
            return root
        if text == "/proc/self/cgroup":
            return proc_cgroup
        return real_path(*args)

    monkeypatch.setattr(worker_resources, "pathlib", SimpleNamespace(Path=factory))


def test_cgroup_memory_file_skips_an_entry_that_escapes_the_cgroup_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cgroup"
    root.mkdir()
    (tmp_path / "escape").mkdir()
    (tmp_path / "escape" / "memory.max").write_text("1\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/../escape\n", encoding="utf-8")
    _redirect_cgroup(monkeypatch, root, proc_cgroup)

    assert worker_resources.cgroup_memory_file("memory.max") is None


def test_cgroup_memory_file_returns_the_process_cgroup_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cgroup"
    (root / "job").mkdir(parents=True)
    (root / "job" / "memory.max").write_text("8192\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    _redirect_cgroup(monkeypatch, root, proc_cgroup)

    assert worker_resources.cgroup_memory_file("memory.max") == root / "job" / "memory.max"


@pytest.mark.parametrize("legacy_value", ["0", str(2**60)])
def test_legacy_memory_limit_outside_the_finite_range_is_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_value: str
) -> None:
    root = tmp_path / "cgroup"
    (root / "job").mkdir(parents=True)
    (root / "job" / "memory.limit_in_bytes").write_text(legacy_value + "\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    _redirect_cgroup(monkeypatch, root, proc_cgroup)

    assert worker_resources.available_resources()["memory_limit_bytes"] is None


def test_legacy_memory_limit_is_reported_when_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cgroup"
    (root / "job").mkdir(parents=True)
    (root / "job" / "memory.limit_in_bytes").write_text("4096\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    _redirect_cgroup(monkeypatch, root, proc_cgroup)

    assert worker_resources.available_resources()["memory_limit_bytes"] == 4096


def test_worker_node_cpu_ids_refuses_a_node_without_manager_metadata(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="CPU metadata is unavailable for node1"):
        worker_resources.worker_node_cpu_ids(tmp_path / "queue", "7", "node1.example")


def test_sample_resources_writes_blank_gpu_fields_when_nvidia_smi_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, returncode=9, stdout="", stderr="no driver")

    monkeypatch.setattr(
        worker_resources,
        "subprocess",
        SimpleNamespace(run=failing_run, TimeoutExpired=subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(worker_resources, "cgroup_memory_file", lambda _name: None)
    sample = tmp_path / "resources.csv"

    worker_resources.sample_resources(sample)

    with sample.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == worker_resources.RESOURCE_SAMPLE_HEADER
    row = rows[1]
    assert len(row) == len(worker_resources.RESOURCE_SAMPLE_HEADER)
    assert row[10] == ""
    assert row[11] == ""


def test_sample_resources_records_gpu_utilisation_when_nvidia_smi_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def succeeding_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, returncode=0, stdout="0, Tesla V100, 37, 1024, 32768\n", stderr=""
        )

    monkeypatch.setattr(
        worker_resources,
        "subprocess",
        SimpleNamespace(run=succeeding_run, TimeoutExpired=subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(worker_resources, "cgroup_memory_file", lambda _name: None)
    sample = tmp_path / "resources.csv"

    worker_resources.sample_resources(sample)

    with sample.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    row = rows[1]
    assert row[10] == "37"
    assert row[11] == "1024"
