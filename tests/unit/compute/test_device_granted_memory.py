"""Environment sizing uses only the granted cgroup or Slurm memory, never host totals."""

from __future__ import annotations

import os

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from compute.environment import device as device_mod

_GiB = 1024**3


def _cfg(n_envs: int) -> DictConfig:
    return OmegaConf.create(
        {
            "env": {"n_envs": n_envs, "data_source": "frames"},
            "ppo": {"n_steps": 2048, "batch_size": 256, "n_epochs": 10},
        }
    )


def _no_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: None)
    monkeypatch.setattr(device_mod, "_read_slurm_memory_limit", lambda: None)


def test_host_meminfo_is_not_read_for_capacity() -> None:
    assert not hasattr(device_mod, "_read_meminfo")


def test_no_visible_limit_reports_zero_granted_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_limits(monkeypatch)
    assert device_mod._granted_memory() == (0, 0)


def test_cgroup_limit_reports_limit_and_limit_minus_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: (100 * _GiB, 30 * _GiB))
    monkeypatch.setattr(device_mod, "_read_slurm_memory_limit", lambda: None)
    assert device_mod._granted_memory() == (100 * _GiB, 70 * _GiB)


def test_slurm_limit_alone_is_total_and_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: None)
    monkeypatch.setattr(device_mod, "_read_slurm_memory_limit", lambda: 64 * _GiB)
    assert device_mod._granted_memory() == (64 * _GiB, 64 * _GiB)


def test_tighter_of_cgroup_and_slurm_limit_bounds_both_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: (100 * _GiB, 10 * _GiB))
    monkeypatch.setattr(device_mod, "_read_slurm_memory_limit", lambda: 32 * _GiB)
    assert device_mod._granted_memory() == (32 * _GiB, 32 * _GiB)


def test_cpu_count_falls_back_to_affinity_not_host_total(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_cpu_count", lambda: None)
    monkeypatch.setattr(device_mod, "_read_slurm_cpu_limit", lambda: None)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {4, 5, 6})
    assert device_mod._affinity_cpu_count() == 3


def test_unlimited_host_admits_one_env_worker_instead_of_host_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_limits(monkeypatch)
    cfg = _cfg(8)
    device_mod.scale_training_cfg(cfg, torch.device("cpu"), "tcn")
    assert int(cfg.env.n_envs) == 1


def test_exact_geometry_on_unlimited_host_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_limits(monkeypatch)
    with pytest.raises(ValueError, match="exact quality-experiment PPO geometry"):
        device_mod.scale_training_cfg(
            _cfg(16), torch.device("cpu"), "tcn", preserve_ppo_geometry=True
        )


def test_cgroup_limit_keeps_requested_envs_when_memory_is_ample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: (256 * _GiB, 0))
    monkeypatch.setattr(device_mod, "_read_slurm_memory_limit", lambda: None)
    cfg = _cfg(4)
    device_mod.scale_training_cfg(cfg, torch.device("cpu"), "tcn")
    assert int(cfg.env.n_envs) == 4


def test_slurm_memory_export_is_read_without_cgroup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "64G")
    monkeypatch.setattr(device_mod, "_read_cgroup_memory_limit", lambda: None)
    assert device_mod._granted_memory() == (64 * _GiB, 64 * _GiB)
