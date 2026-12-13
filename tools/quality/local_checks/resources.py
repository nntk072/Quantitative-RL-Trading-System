"""Resource-aware worker sizing and cache namespaces without changing host settings."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any


def _read_cgroup_number(path: Path) -> int | None:
    """Read a cgroup integer, treating an unlimited or unavailable value as unknown."""
    try:
        value = path.read_text().strip()
        return int(value) if value != "max" else None
    except (OSError, ValueError):
        return None


def cgroup_directory(proc: Path = Path("/proc/self/cgroup")) -> Path | None:
    """Resolve the current cgroup v2 path, refusing traversal outside the mount.

    Args:
        proc: Procfs cgroup membership file. Its cgroup v2 ``0::`` entry names the directory.

    Returns:
        Resolved cgroup v2 directory under ``/sys/fs/cgroup``, or None when the membership file is
        unreadable, has no v2 entry, or the resolved path escapes the mount or is not a directory.
    """
    try:
        line = next(row for row in proc.read_text().splitlines() if row.startswith("0::"))
    except (OSError, StopIteration):
        return None
    mount = Path("/sys/fs/cgroup")
    directory = (mount / line[3:].lstrip("/")).resolve()
    return directory if directory.is_relative_to(mount) and directory.is_dir() else None


def _cgroup_limits(directory: Path | None) -> tuple[int | None, int | None]:
    """Collect the tightest CPU quota and memory headroom across cgroup ancestors."""
    if directory is None:
        return None, None
    cpu_limits: list[int] = []
    memory_limits: list[int] = []
    for parent in (directory, *directory.parents):
        if not parent.is_relative_to("/sys/fs/cgroup"):
            break
        try:
            quota, period = (parent / "cpu.max").read_text().split()
            if quota != "max" and int(period) > 0:
                cpu_limits.append(max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
        limit = _read_cgroup_number(parent / "memory.max")
        used = _read_cgroup_number(parent / "memory.current")
        if limit is not None and used is not None:
            memory_limits.append(max(0, limit - used))
    return min(cpu_limits, default=None), min(memory_limits, default=None)


def _host_memory_available() -> int | None:
    """Read the host available-memory estimate when exposed."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def worker_capacity_budget(
    requested: int,
    worker_mib: int,
    *,
    available_bytes: int | None,
    affinity_cpus: int,
    quota_cpus: int | None = None,
    reserve_mib: int = 512,
) -> dict[str, Any]:
    """Size workers conservatively; unknown RAM admits one worker, not unlimited work.

    Args:
        requested: Requested worker count; must be at least 1.
        worker_mib: Estimated resident memory per worker in MiB; must be at least 1.
        available_bytes: Available memory in bytes. ``None`` means unknown, which admits one worker.
        affinity_cpus: CPUs in the process affinity mask; must be at least 1.
        quota_cpus: Optional CPU quota. ``None`` or 0 means the affinity count applies.
        reserve_mib: Memory in MiB kept free for the host; must be non-negative.

    Returns:
        Dict with ``status`` (``ok`` or ``insufficient_resources``), the admitted ``workers`` count,
        the ``cpu_limit`` and ``memory_limit`` used, and the ``available_bytes``,
        ``worker_mib_estimate`` and ``reserve_mib`` inputs.

    Raises:
        ValueError: If the worker budget is invalid.
    """
    if min(requested, worker_mib, affinity_cpus) < 1 or reserve_mib < 0:
        raise ValueError("Invalid worker budget")
    cpu = min(requested, affinity_cpus, quota_cpus or affinity_cpus)
    memory = (
        1
        if available_bytes is None
        else max(0, (available_bytes // (1024 * 1024) - reserve_mib) // worker_mib)
    )
    workers = min(cpu, memory)
    return {
        "status": "ok" if workers else "insufficient_resources",
        "workers": workers,
        "cpu_limit": cpu,
        "memory_limit": memory,
        "available_bytes": available_bytes,
        "worker_mib_estimate": worker_mib,
        "reserve_mib": reserve_mib,
    }


def discover_worker_capacity(
    requested: int, worker_mib: int, reserve_mib: int = 512
) -> dict[str, Any]:
    """Combine affinity, cgroup ancestor quotas and available host memory.

    Args:
        requested: Requested worker count.
        worker_mib: Estimated memory per worker in MiB.
        reserve_mib: Memory in MiB kept free for the host.

    Returns:
        Budget dict from ``worker_capacity_budget``, using the process CPU affinity, the cgroup CPU
        quota, and the smaller of host available memory and the cgroup memory limit.
    """
    affinity = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    quota, cgroup_ram = _cgroup_limits(cgroup_directory())
    available = min(
        (n for n in (_host_memory_available(), cgroup_ram) if n is not None), default=None
    )
    return worker_capacity_budget(
        requested,
        worker_mib,
        available_bytes=available,
        affinity_cpus=affinity,
        quota_cpus=quota,
        reserve_mib=reserve_mib,
    )


def quality_cache_key(lock: Path, profile: str, tool_versions: dict[str, str]) -> str:
    """Separate CPU/GPU/analyzer caches by lock, ABI, platform and actual tool versions.

    Args:
        lock: Lockfile whose bytes are hashed into the key.
        profile: Quality profile name; must be non-empty.
        tool_versions: Mapping from tool name to its actual installed version. Every version must be
            non-empty.

    Returns:
        SHA-256 hex digest over the lockfile hash, profile, Python version and implementation,
        machine, system and tool versions.

    Raises:
        ValueError: If the profile or actual tool versions are missing.
    """
    if not profile or not tool_versions or any(not v for v in tool_versions.values()):
        raise ValueError("Cache identity requires a profile and actual tool versions")
    payload = {
        "lock": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "profile": profile,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.system(),
        "tools": tool_versions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def schedule_resource_waves(
    groups: dict[str, tuple[float, int]], workers: int, memory_mib: int
) -> list[list[str]]:
    """Plan duration-balanced waves, respecting per-group memory and concurrent limits.

    Args:
        groups: Mapping from group name to ``(duration_seconds, memory_mib)``.
        workers: Maximum number of groups per wave; must be at least 1.
        memory_mib: Memory budget per wave in MiB. Each group's memory must be positive and no
            larger than this value.

    Returns:
        List of waves, each a list of group names. Groups are placed longest first into the first
        wave that has a free slot and enough memory.

    Raises:
        ValueError: If the scheduling capacity, a group duration, or a memory estimate is invalid.
    """
    if workers < 1 or memory_mib < 1:
        raise ValueError("Invalid scheduling capacity")
    for seconds, ram in groups.values():
        if not math.isfinite(seconds) or seconds < 0 or not 0 < ram <= memory_mib:
            raise ValueError("Invalid group duration or memory estimate")
    waves: list[list[str]] = []
    used: list[int] = []
    for name, (_, ram) in sorted(groups.items(), key=lambda item: (-item[1][0], item[0])):
        for i, wave in enumerate(waves):
            if len(wave) < workers and used[i] + ram <= memory_mib:
                wave.append(name)
                used[i] += ram
                break
        else:
            waves.append([name])
            used.append(ram)
    return waves


def accelerator_capability() -> dict[str, Any]:
    """Identify real CUDA or ROCm hardware and exercise a small device computation.

    Returns:
        Dict with ``status`` (``ok``, ``missing_tool`` or ``missing_resource``) and ``backend``.
        When a CUDA or ROCm device is usable it also holds device details and the result of a small
        device computation.

    Raises:
        RuntimeError: If the accelerator smoke computation fails.
    """
    try:
        import torch
    except ImportError:
        return {"status": "missing_tool", "backend": None, "reason": "torch_unavailable"}
    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    backend = "rocm" if hip else "cuda" if cuda else None
    result = {
        "backend": backend,
        "torch_version": str(torch.__version__),
        "cuda_version": cuda,
        "hip_version": hip,
        "device_count": torch.cuda.device_count(),
    }
    if not backend or not torch.cuda.is_available():
        return {**result, "status": "missing_resource", "reason": "accelerator_unavailable"}
    device = torch.tensor([1.0, 2.0], device="cuda")
    value = float((device * device).sum().item())
    torch.cuda.synchronize()
    if not device.is_cuda or value != 5.0:
        raise RuntimeError("Accelerator smoke computation failed")
    return {
        **result,
        "status": "ok",
        "device_name": torch.cuda.get_device_name(0),
        "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "device_smoke": True,
    }
