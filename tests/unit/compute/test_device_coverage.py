"""Device sizing helpers: RAM-tier fallthrough, divisor search, and cgroup v2 memory-limit selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from compute.environment import device

_GiB = 1024**3


def _redirect_paths(monkeypatch: pytest.MonkeyPatch, mapping: dict[str, Path]) -> None:
    """Point the absolute cgroup and proc paths that ``device`` constructs at fixture files."""
    real_path = Path

    def factory(*args: str) -> Path:
        path = real_path(*args)
        text = str(path)
        for prefix, target in mapping.items():
            if text == prefix:
                return target
            if text.startswith(prefix + "/"):
                return target / text[len(prefix) + 1 :]
        return path

    monkeypatch.setattr(device, "Path", factory)


def test_gpu_target_falls_back_to_32_when_host_ram_is_unmeasured() -> None:
    assert device._gpu_n_envs_target(80 * _GiB, 600 * _GiB) == 128
    assert device._gpu_n_envs_target(80 * _GiB, -1) == 32


def test_largest_divisor_pow2_skips_powers_that_do_not_divide_rollout() -> None:
    assert device._largest_divisor_pow2(6, 8) == 2
    assert device._largest_divisor_pow2(8, 8) == 8


def test_cgroup_memory_limit_is_read_from_the_process_cgroup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cgroup_root = tmp_path / "cgroup"
    job = cgroup_root / "job"
    job.mkdir(parents=True)
    (job / "memory.max").write_text("2048\n", encoding="utf-8")
    (job / "memory.current").write_text("512\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    _redirect_paths(
        monkeypatch,
        {"/sys/fs/cgroup": cgroup_root, "/proc/self/cgroup": proc_cgroup},
    )

    assert device._read_cgroup_memory_limit() == (2048, 512)


def test_zero_cgroup_memory_limit_is_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cgroup_root = tmp_path / "cgroup"
    job = cgroup_root / "job"
    job.mkdir(parents=True)
    (job / "memory.max").write_text("0\n", encoding="utf-8")
    (job / "memory.current").write_text("10\n", encoding="utf-8")
    proc_cgroup = tmp_path / "self_cgroup"
    proc_cgroup.write_text("0::/job\n", encoding="utf-8")
    _redirect_paths(
        monkeypatch,
        {"/sys/fs/cgroup": cgroup_root, "/proc/self/cgroup": proc_cgroup},
    )

    assert device._read_cgroup_memory_limit() is None
