"""Cross-platform local hardware and optional Triton Slurm resource detection."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _detect_ram_gb() -> tuple[float, float]:
    """Detect total and available system RAM in GiB without external dependencies.

    Returns:
        Tuple of ``(total_gb, available_gb)``. Returns ``(0.0, 0.0)`` when unavailable.
    """
    if os.name == "nt":
        try:

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gib = 1024.0**3
                return round(stat.ullTotalPhys / gib, 2), round(stat.ullAvailPhys / gib, 2)
        except Exception:
            return 0.0, 0.0
        return 0.0, 0.0

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    token = parts[1].strip().split()[0]
                    if token.isdigit():
                        values[key] = int(token)
            total_kb = values.get("MemTotal", 0)
            avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
            kib_to_gib = 1024.0**2
            total_gb = total_kb / kib_to_gib
            avail_gb = avail_kb / kib_to_gib
            # Slurm jobs are constrained by cgroup v2 while /proc/meminfo exposes the full node.
            cg_max = Path("/sys/fs/cgroup/memory.max")
            cg_cur = Path("/sys/fs/cgroup/memory.current")
            if cg_max.is_file():
                raw_max = cg_max.read_text(encoding="utf-8").strip()
                if raw_max.isdigit():
                    cg_total_gb = int(raw_max) / (1024.0**3)
                    if 0.0 < cg_total_gb < total_gb:
                        total_gb = cg_total_gb
                        if cg_cur.is_file():
                            raw_cur = cg_cur.read_text(encoding="utf-8").strip()
                            if raw_cur.isdigit():
                                avail_gb = max(0.0, cg_total_gb - int(raw_cur) / (1024.0**3))
            return round(total_gb, 2), round(avail_gb, 2)
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


def _detect_gpu_info() -> dict[str, Any]:
    """Inspect PyTorch accelerator availability without allocating GPU memory.

    Returns:
        Dictionary describing PyTorch version, CUDA/ROCm availability, device name,
        and VRAM in GiB.
    """
    info: dict[str, Any] = {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "torch_version": None,
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "vram_gb": None,
    }
    if not info["torch_installed"]:
        return info
    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["device_count"] = int(torch.cuda.device_count())
            info["device_name"] = str(props.name)
            info["vram_gb"] = round(float(props.total_memory) / (1024.0**3), 2)
    except Exception:
        return info
    return info


def _detect_slurm_jobs() -> tuple[bool, list[dict[str, str]]]:
    """Query active user Slurm jobs read-only when running on a Slurm host.

    Returns:
        Tuple of ``(slurm_available, jobs_list)``.
    """
    squeue = shutil.which("squeue")
    if squeue is None:
        return False, []
    try:
        proc = subprocess.run(
            [squeue, "--me", "-h", "-o", "%i|%j|%P|%T|%M|%l|%R"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0:
            return True, []
        jobs: list[dict[str, str]] = []
        for line in proc.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 7:
                jobs.append(
                    {
                        "job_id": parts[0].strip(),
                        "name": parts[1].strip(),
                        "partition": parts[2].strip(),
                        "state": parts[3].strip(),
                        "elapsed": parts[4].strip(),
                        "limit": parts[5].strip(),
                        "node_or_reason": parts[6].strip(),
                    }
                )
        return True, jobs
    except Exception:
        return True, []


def detect_compute_resources(repo_root: Path) -> dict[str, Any]:
    """Collect local machine capacity, recommendations, and optional Triton Slurm status.

    Args:
        repo_root: Resolved repository root path used for disk capacity reporting.

    Returns:
        Dictionary containing hardware gauges, GPU/Rust flags, recommended local
        training parameters, and Slurm job rows when available.
    """
    cpu_count = os.cpu_count() or 1
    load_avg: tuple[float, float, float] | None = None
    if hasattr(os, "getloadavg"):
        try:
            raw = os.getloadavg()
            load_avg = (round(raw[0], 2), round(raw[1], 2), round(raw[2], 2))
        except OSError:
            load_avg = None

    ram_total_gb, ram_avail_gb = _detect_ram_gb()
    ram_used_gb = round(max(0.0, ram_total_gb - ram_avail_gb), 2)
    disk = shutil.disk_usage(repo_root)
    disk_total_gb = round(disk.total / (1024.0**3), 1)
    disk_free_gb = round(disk.free / (1024.0**3), 1)
    disk_used_gb = round(max(0.0, disk_total_gb - disk_free_gb), 1)

    gpu = _detect_gpu_info()
    qrl_native_available = importlib.util.find_spec("qrl_native") is not None
    slurm_available, slurm_jobs = _detect_slurm_jobs()

    rec_n_envs = max(1, min(16, max(1, cpu_count - 1)))
    if ram_avail_gb > 0.0 and ram_avail_gb < 6.0:
        rec_n_envs = min(rec_n_envs, 2)
    rec_batch = 256 if gpu["cuda_available"] else (128 if cpu_count >= 8 else 64)
    rec_device = "cuda" if gpu["cuda_available"] else "cpu"

    return {
        "hostname": platform.node() or "localhost",
        "platform": platform.platform(),
        "os_name": sys.platform,
        "python_version": platform.python_version(),
        "cpu_count": cpu_count,
        "load_avg": list(load_avg) if load_avg is not None else None,
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_total_gb": disk_total_gb,
        "disk_used_gb": disk_used_gb,
        "disk_free_gb": disk_free_gb,
        "qrl_native_available": qrl_native_available,
        "gpu": gpu,
        "slurm_available": slurm_available,
        "slurm_jobs": slurm_jobs,
        "recommendations": {
            "recommended_device": rec_device,
            "recommended_n_envs": rec_n_envs,
            "recommended_batch_size": rec_batch,
            "repo_root": str(repo_root.resolve()),
        },
    }
