"""Build CPU/GPU-bound Slurm worker requests and sample allocation resources."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]

WORKER_CPU_AFFINITY_GUARD = ROOT / "scripts" / "compute" / "slurm" / "verify_worker_cpu_affinity.py"
# Headroom kept back from every node. Shared by the worker planner and admission control.
DEFAULT_CPU_RESERVE_PER_NODE = 1
DEFAULT_MEMORY_RESERVE_GIB = 64.0

__all__ = [
    "DEFAULT_CPU_RESERVE_PER_NODE",
    "DEFAULT_MEMORY_RESERVE_GIB",
    "ROOT",
    "WORKER_CPU_AFFINITY_GUARD",
    "available_resources",
    "cgroup_memory_file",
    "cpu_mask_for_range",
    "cpu_mask_for_slot",
    "gpu_memory_inventory",
    "expand_slurm_hosts",
    "plan_worker_capacity",
    "resolve_worker_nodes",
    "RESOURCE_SAMPLE_HEADER",
    "sample_resources",
    "summarize_resource_samples",
    "write_resource_summary",
    "utc",
    "worker_command",
    "worker_node_cpu_ids",
    "worker_node_resources",
]


def utc() -> str:
    """Return the current UTC timestamp in ISO 8601 format.

    Returns:
        Timezone-aware UTC timestamp string.
    """
    return dt.datetime.now(dt.UTC).isoformat()


def cgroup_memory_file(name: str) -> pathlib.Path | None:
    """Locate a memory-controller file under this process's cgroup.

    Args:
        name: Memory-controller file name, such as ``memory.max``.

    Returns:
        An existing file under ``/sys/fs/cgroup`` (v2 or v1 layout), or ``None``.
    """
    root = pathlib.Path("/sys/fs/cgroup")
    try:
        entries = pathlib.Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        entries = []
    for entry in entries:
        parts = entry.split(":", maxsplit=2)
        if len(parts) != 3:
            continue
        _hierarchy, controllers, relative = parts
        if controllers == "":
            base = root / relative.lstrip("/")
        elif "memory" in controllers.split(","):
            base = root / "memory" / relative.lstrip("/")
        else:
            continue
        candidate = base / name
        try:
            candidate.resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        if candidate.is_file():
            return candidate
    for fallback in (root / name, root / "memory" / name):
        try:
            fallback.resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        if fallback.is_file():
            return fallback
    return None


def available_resources() -> dict[str, Any]:
    """Report CPU affinity and the tightest visible host-memory limit.

    Returns:
        CPU IDs, effective CPU count, and memory limit in bytes, or ``None`` when
        the memory limit is unavailable.
    """
    mem_limit: int | None = None
    memory = cgroup_memory_file("memory.max")
    if memory is not None:
        # Slurm task cgroups often report "max" while a parent job cgroup
        # carries the actual allocation limit. Use the tightest finite limit
        # visible from this task instead of treating that allocation as unbound.
        for parent in (memory, *memory.parents):
            if not parent.is_relative_to(pathlib.Path("/sys/fs/cgroup")):
                break
            candidate = parent / "memory.max"
            try:
                value = candidate.read_text().strip()
            except OSError:
                continue
            if value.isdigit() and 0 < int(value) < 2**60:
                mem_limit = int(value) if mem_limit is None else min(mem_limit, int(value))
    if not mem_limit:
        memory = cgroup_memory_file("memory.limit_in_bytes")
        if memory is not None and memory.read_text().strip().isdigit():
            legacy_value = int(memory.read_text().strip())
            if 0 < legacy_value < 2**60:
                mem_limit = legacy_value
    cpu_ids = sorted(os.sched_getaffinity(0))
    return {
        "memory_limit_bytes": mem_limit,
        "cpu_affinity": len(cpu_ids),
        "cpu_ids": cpu_ids,
    }


def gpu_memory_inventory() -> list[dict[str, Any]]:
    """Return memory capacity for GPUs visible to this Slurm task.

    Returns:
        One record per GPU with ``index``, ``uuid``, ``name``, ``total_bytes``, and
        ``free_bytes``, filtered by ``CUDA_VISIBLE_DEVICES`` when set; empty if
        ``nvidia-smi`` is unavailable or fails.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    records: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            records.append(
                {
                    "index": int(fields[0]),
                    "uuid": fields[1],
                    "name": fields[2],
                    "total_bytes": int(fields[3]) * 1024**2,
                    "free_bytes": int(fields[4]) * 1024**2,
                }
            )
        except ValueError:
            continue
    visible_setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_setting is None:
        return records
    visible = [item.strip() for item in visible_setting.split(",") if item.strip()]
    if not visible:
        return []
    selected = [
        record
        for token in visible
        for record in records
        if token == str(record["index"]) or token == record["uuid"]
    ]
    return selected


def cpu_mask_for_slot(cpu_ids: list[int], slot: int, cpus: int) -> tuple[str, list[int]]:
    """Assign a distinct contiguous slice of allocated CPU IDs to one worker.

    Args:
        cpu_ids: CPU IDs available to the allocation, in order.
        slot: Zero-based worker slot; the slice starts at ``slot * cpus``.
        cpus: Number of CPUs per worker.

    Returns:
        Hexadecimal CPU mask string and the selected CPU IDs.

    Raises:
        ValueError: If ``slot`` is negative, ``cpus`` is not positive, or too few CPUs remain.
    """
    if slot < 0 or cpus <= 0:
        raise ValueError("CPU slot and worker CPU count must be non-negative/positive")
    return cpu_mask_for_range(cpu_ids, slot * cpus, cpus)


def cpu_mask_for_range(cpu_ids: list[int], start: int, cpus: int) -> tuple[str, list[int]]:
    """Assign an explicit contiguous range from the allocation CPU set.

    Args:
        cpu_ids: CPU IDs available to the allocation, in order.
        start: Index in ``cpu_ids`` of the first CPU to select.
        cpus: Number of CPUs to select.

    Returns:
        Hexadecimal CPU mask string and the selected CPU IDs.

    Raises:
        ValueError: If ``start`` is negative, ``cpus`` is not positive, or too few CPUs remain.
    """
    if start < 0 or cpus <= 0:
        raise ValueError("CPU range start and worker CPU count must be non-negative/positive")
    selected = cpu_ids[start : start + cpus]
    if len(selected) != cpus:
        raise ValueError(f"CPU range needs {cpus} CPUs but only {len(selected)} remain")
    mask = sum(1 << cpu for cpu in selected)
    return f"0x{mask:x}", selected


def worker_node_cpu_ids(queue_root: pathlib.Path, job_id: str, node: str) -> list[int]:
    """Read the CPU set advertised by the persistent manager on one worker node.

    Args:
        queue_root: Root directory of the worker queue.
        job_id: Slurm job ID that owns the queue subdirectory.
        node: Node name, possibly fully qualified.

    Returns:
        Sorted CPU IDs from the node's ready marker.

    Raises:
        RuntimeError: If the marker is unreadable, names another node or job, or
            holds an empty, duplicated, or invalid CPU set.
    """
    ready = queue_root / job_id / node.split(".", maxsplit=1)[0] / "ready"
    try:
        metadata = json.loads(ready.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"worker manager CPU metadata is unavailable for {node}: {exc}") from exc
    node_key = node.split(".", maxsplit=1)[0]
    if metadata.get("node") != node_key or str(metadata.get("job_id")) != job_id:
        raise RuntimeError(f"worker manager CPU metadata identity mismatch for {node}")
    cpu_ids = metadata.get("cpu_ids")
    if (
        not isinstance(cpu_ids, list)
        or not cpu_ids
        or any(not isinstance(cpu, int) or cpu < 0 for cpu in cpu_ids)
        or len(set(cpu_ids)) != len(cpu_ids)
    ):
        raise RuntimeError(f"worker manager advertised an invalid CPU set for {node}")
    return sorted(cpu_ids)


def worker_node_resources(queue_root: pathlib.Path, job_id: str, node: str) -> dict[str, Any]:
    """Read validated CPU, RAM, and GPU capacity advertised by a node manager.

    Args:
        queue_root: Root directory of the worker queue.
        job_id: Slurm job ID that owns the queue subdirectory.
        node: Node name, possibly fully qualified.

    Returns:
        Mapping with ``node``, sorted ``cpu_ids``, ``memory_limit_bytes`` (``None`` if unknown),
        and ``gpu_memory`` records.

    Raises:
        RuntimeError: If the marker is unreadable, names another node or job, or
            holds invalid CPU, memory, or GPU metadata.
    """
    ready = queue_root / job_id / node.split(".", maxsplit=1)[0] / "ready"
    try:
        metadata = json.loads(ready.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"worker manager resource metadata is unavailable for {node}: {exc}"
        ) from exc
    node_key = node.split(".", maxsplit=1)[0]
    if metadata.get("node") != node_key or str(metadata.get("job_id")) != job_id:
        raise RuntimeError(f"worker manager resource metadata identity mismatch for {node}")
    cpu_ids = metadata.get("cpu_ids")
    memory_limit = metadata.get("memory_limit_bytes", 0)
    gpus = metadata.get("gpu_memory", [])
    if (
        not isinstance(cpu_ids, list)
        or not cpu_ids
        or any(not isinstance(cpu, int) or cpu < 0 for cpu in cpu_ids)
        or len(set(cpu_ids)) != len(cpu_ids)
        or (memory_limit is not None and (not isinstance(memory_limit, int) or memory_limit < 0))
        or not isinstance(gpus, list)
        or any(
            not isinstance(gpu, dict)
            or not isinstance(gpu.get("total_bytes"), int)
            or not isinstance(gpu.get("free_bytes"), int)
            or gpu["total_bytes"] <= 0
            or gpu["free_bytes"] < 0
            for gpu in gpus
        )
    ):
        raise RuntimeError(f"worker manager advertised invalid resource metadata for {node}")
    return {
        "node": node_key,
        "cpu_ids": sorted(cpu_ids),
        "memory_limit_bytes": memory_limit,
        "gpu_memory": gpus,
    }


# Safety factor the planner applies to the per-worker RAM estimate (the same value the runner exports).
WORKER_MEMORY_SAFETY_FACTOR: float = 1.35


def estimated_worker_gib(n_envs: int, data_source: str) -> int:
    """Return the planning RAM estimate, in GiB, for one experiment worker.

    Args:
        n_envs: Environments per worker; one of 4, 8, 16, 32 or 64.
        data_source: Data source name; the ``bundle`` source is smaller at 64 environments.

    Returns:
        The estimated working set of one worker, in GiB.
    """
    estimate = {4: 12, 8: 19, 16: 35, 32: 67, 64: 132}[n_envs]
    if data_source == "bundle" and n_envs == 64:
        estimate = 30
    return estimate


def worker_memory_request_bytes(n_envs: int, data_source: str, memory_safety_factor: float) -> int:
    """Return the per-worker RAM budget the runner exports to its worker shim (R2b).

    The budget is the planning estimate times the safety factor, in bytes. The shim admits a
    request only when this budget fits, so the runner and the planner use one estimate.

    Args:
        n_envs: Environments per worker.
        data_source: Data source name.
        memory_safety_factor: Safety factor applied by the planner, at least 1.

    Returns:
        The budget in bytes, a positive integer.
    """
    return int(estimated_worker_gib(n_envs, data_source) * memory_safety_factor * 1024**3)


def plan_worker_capacity(
    node_resources: dict[str, dict[str, Any]],
    *,
    n_envs: int,
    data_source: str,
    gpus_per_node: int,
    max_workers_per_gpu: int = 9,
    gpu_memory_per_worker_gib: float = 8.0,
    gpu_memory_reserve_fraction: float = 0.2,
    cpu_reserve_per_node: int = DEFAULT_CPU_RESERVE_PER_NODE,
    memory_reserve_gib: float = DEFAULT_MEMORY_RESERVE_GIB,
    memory_safety_factor: float = WORKER_MEMORY_SAFETY_FACTOR,
) -> dict[str, Any]:
    """Plan concurrent variant slots from per-node CPU, RAM, and GPU limits.

    The RAM estimates match the conservative experiment-run preflight. The GPU
    estimate reserves 20% of device memory and defaults to 8 GiB per worker;
    launchers can lower concurrency with ``max_workers_per_gpu`` when measured
    model peaks demand more headroom.

    Args:
        node_resources: Per-node ``cpu_ids``, ``memory_limit_bytes``, and ``gpu_memory`` records.
        n_envs: Environments per worker; selects the RAM estimate per worker.
        data_source: ``bundle`` lowers the estimate for 64 environments.
        gpus_per_node: GPUs considered on each node.
        max_workers_per_gpu: Ceiling on workers sharing one GPU.
        gpu_memory_per_worker_gib: GPU memory assumed per worker, in GiB.
        gpu_memory_reserve_fraction: Fraction of total GPU memory kept unused, in [0, 1).
        cpu_reserve_per_node: CPUs left for the manager and system.
        memory_reserve_gib: Host RAM left unused, in GiB.
        memory_safety_factor: Multiplier of at least 1 on the per-worker RAM estimate.

    Returns:
        Total ``workers``, the planning parameters, and per-node capacities under ``nodes``.

    Raises:
        ValueError: If ``n_envs`` is not 4, 8, 16, 32, or 64, or a planning limit is out of range.
    """
    if n_envs not in {4, 8, 16, 32, 64}:
        raise ValueError("n-envs not benchmarked for memory: choose 4,8,16,32,64")
    if (
        gpus_per_node <= 0
        or max_workers_per_gpu <= 0
        or gpu_memory_per_worker_gib <= 0
        or not 0 <= gpu_memory_reserve_fraction < 1
        or cpu_reserve_per_node < 0
        or memory_reserve_gib < 0
        or memory_safety_factor < 1
    ):
        raise ValueError("worker resource planning limits are invalid")

    estimated_per_worker_gib = estimated_worker_gib(n_envs, data_source)
    minimum_cpus_per_worker = max(2, math.ceil(n_envs / 2))
    planned_nodes: dict[str, dict[str, Any]] = {}
    for node, resources in sorted(node_resources.items()):
        cpu_ids = list(resources.get("cpu_ids", []))
        memory_bytes = int(resources.get("memory_limit_bytes") or 0)
        gpu_memory = list(resources.get("gpu_memory", []))[:gpus_per_node]
        cpu_capacity = max(
            0,
            (len(cpu_ids) - cpu_reserve_per_node) // minimum_cpus_per_worker,
        )
        if memory_bytes:
            memory_gib = memory_bytes / 1024**3
            memory_capacity = max(
                0,
                math.floor(
                    (memory_gib - memory_reserve_gib)
                    / (estimated_per_worker_gib * memory_safety_factor)
                ),
            )
        else:
            memory_gib = None
            # Without a cgroup or Slurm memory limit, admit only one worker;
            # do not mistake an unknown limit for unbounded RAM.
            memory_capacity = min(1, cpu_capacity)

        if gpu_memory:
            gpu_capacity = 0
            gpu_slots: list[int] = []
            for gpu in gpu_memory:
                total_gib = int(gpu["total_bytes"]) / 1024**3
                free_gib = int(gpu["free_bytes"]) / 1024**3
                usable_gib = min(
                    free_gib,
                    total_gib * (1.0 - gpu_memory_reserve_fraction),
                )
                slots = min(
                    max_workers_per_gpu,
                    max(0, math.floor(usable_gib / gpu_memory_per_worker_gib)),
                )
                gpu_slots.append(slots)
                gpu_capacity += slots
        else:
            # Older managers may not advertise VRAM. GH200 runs can still use
            # the configured share ceiling, while unknown types fail closed.
            gpu_capacity = (
                max_workers_per_gpu * gpus_per_node
                if str(resources.get("gpu_type", "")).lower() == "gh200"
                else gpus_per_node
            )
            gpu_slots = [gpu_capacity]
        capacity = min(cpu_capacity, memory_capacity, gpu_capacity)
        worker_cpus = (len(cpu_ids) - cpu_reserve_per_node) // capacity if capacity > 0 else 0
        if worker_cpus < minimum_cpus_per_worker:
            capacity = 0
            worker_cpus = 0
        planned_nodes[node] = {
            "workers": capacity,
            "worker_cpus": worker_cpus,
            "cpu_capacity": cpu_capacity,
            "memory_capacity": memory_capacity,
            "gpu_capacity": gpu_capacity,
            "estimated_worker_memory_gib": estimated_per_worker_gib,
            "memory_limit_gib": memory_gib,
            "gpu_slots_per_device": gpu_slots,
        }
    return {
        "workers": sum(int(item["workers"]) for item in planned_nodes.values()),
        "minimum_cpus_per_worker": minimum_cpus_per_worker,
        "memory_reserve_gib": memory_reserve_gib,
        "memory_safety_factor": memory_safety_factor,
        "gpu_memory_per_worker_gib": gpu_memory_per_worker_gib,
        "gpu_memory_reserve_fraction": gpu_memory_reserve_fraction,
        "max_workers_per_gpu": max_workers_per_gpu,
        "nodes": planned_nodes,
    }


def expand_slurm_hosts(node_list: str) -> list[str]:
    """Expand a Slurm host expression, preserving the scheduler's host order.

    Args:
        node_list: Slurm host expression, such as ``node[01-04]``.

    Returns:
        Host names in the order ``scontrol show hostnames`` returns them.

    Raises:
        ValueError: If ``scontrol`` fails or the expansion is empty or has duplicates.
    """
    result = subprocess.run(
        ["scontrol", "show", "hostnames", node_list],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if result.returncode != 0:
        raise ValueError(f"could not expand Slurm node list {node_list!r}: {result.stderr.strip()}")
    hosts = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not hosts or len(hosts) != len(set(hosts)):
        raise ValueError("Slurm node list expanded to no hosts or duplicate hosts")
    return hosts


def worker_command(
    command: list[str],
    *,
    node: str | None,
    gpu_type: str,
    cpus: int,
    gpu_count: int = 1,
    gpu_id: int = 0,
    available_gpu_count: int | None = None,
    cpu_mask: str | None = None,
    expected_cpu_ids: list[int] | None = None,
    step_cpus: int | None = None,
) -> list[str]:
    """Build a worker request with per-worker GPU count and allocation GPU index.

    Args:
        command: Worker command to run.
        node: Target node; ``None`` returns ``command`` unchanged.
        gpu_type: GPU type name for ``--gpus``.
        cpus: CPUs the worker is allowed to use.
        gpu_count: GPUs requested for this worker.
        gpu_id: Allocation GPU index bound to the worker.
        available_gpu_count: GPUs visible in the allocation; defaults to ``gpu_count``.
        cpu_mask: Hex CPU mask for ``--cpu-bind``; requires ``expected_cpu_ids``.
        expected_cpu_ids: CPU IDs checked by the affinity guard before the command runs.
        step_cpus: CPUs reserved for the ``srun`` step; defaults to ``cpus``.

    Returns:
        ``srun`` argument list, or ``command`` itself when ``node`` is ``None``.

    Raises:
        ValueError: If the GPU count or binding index is invalid, only one of
            ``cpu_mask`` and ``expected_cpu_ids`` is given, or ``step_cpus`` is below ``cpus``.
    """
    if node is None:
        return command
    visible_gpu_count = gpu_count if available_gpu_count is None else available_gpu_count
    if (
        gpu_count < 0
        or visible_gpu_count < 0
        or (gpu_count > 0 and visible_gpu_count == 0)
        or (visible_gpu_count > 0 and not 0 <= gpu_id < visible_gpu_count)
    ):
        raise ValueError("worker GPU count or binding index is invalid")
    if (cpu_mask is None) != (expected_cpu_ids is None):
        raise ValueError("CPU mask and expected CPU IDs must be provided together")
    allocated_cpus = cpus if step_cpus is None else step_cpus
    if allocated_cpus < cpus:
        raise ValueError("Slurm step CPU envelope cannot be smaller than the worker CPU mask")
    result = [
        "srun",
        "--overlap",
        "--nodes=1",
        "--ntasks=1",
        f"--nodelist={node}",
        f"--cpus-per-task={allocated_cpus}",
    ]
    if gpu_count:
        result.extend([f"--gpus={gpu_type}:{gpu_count}", f"--gpu-bind=map_gpu:{gpu_id}"])
    cpu_binding = f"mask_cpu:{cpu_mask}" if cpu_mask is not None else "cores"
    worker_command = command
    if cpu_mask is not None and expected_cpu_ids is not None:
        worker_command = [
            sys.executable,
            str(WORKER_CPU_AFFINITY_GUARD),
            "--expected-cpus",
            ",".join(str(cpu) for cpu in expected_cpu_ids),
            "--",
            *command,
        ]
    result.extend(
        [
            f"--cpu-bind={cpu_binding}",
            "--chdir",
            str(ROOT),
            "--export=ALL",
            *worker_command,
        ]
    )
    return result


def resolve_worker_nodes(raw: str | None, *, dry_run: bool) -> list[str]:
    """Resolve requested worker hosts and validate them against the allocation.

    Args:
        raw: Comma-separated host list, or ``None`` when no list was supplied.
        dry_run: Whether to validate syntax without requiring Slurm state.

    Returns:
        Validated worker host names in the requested order.

    Raises:
        ValueError: If hosts are duplicated or outside the current allocation.
    """
    if not raw:
        return []
    if dry_run:
        requested = [host.strip() for host in raw.split(",") if host.strip()]
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("worker node list is empty or contains duplicates")
        return requested
    # Inside an `srun` control step SLURM_JOB_NODELIST may describe only that
    # step's nodes; SLURM_NODELIST retains the full parent allocation.
    job_node_list = os.getenv("SLURM_NODELIST") or os.getenv("SLURM_JOB_NODELIST")
    if not job_node_list:
        raise ValueError("--worker-nodes requires an existing multi-node Slurm allocation")
    allocated = set(expand_slurm_hosts(job_node_list))
    requested = expand_slurm_hosts(raw)
    outside = sorted(set(requested) - allocated)
    if outside:
        raise ValueError(f"worker nodes are outside the Slurm allocation: {outside}")
    return requested


RESOURCE_SAMPLE_HEADER = [
    "timestamp_utc",
    "elapsed_s",
    "slurm_job_id",
    "cpus_allocated",
    "load_1m",
    "job_mem_limit_bytes",
    "job_mem_current_bytes",
    "job_mem_peak_bytes",
    "gpu_index",
    "gpu_name",
    "gpu_util_pct",
    "gpu_mem_used_mib",
    "gpu_mem_total_mib",
]


def job_memory_file(name: str) -> pathlib.Path | None:
    """Locate a memory-controller file for the whole Slurm job, across all steps.

    Args:
        name: Memory-controller file name, such as ``memory.current``.

    Returns:
        The job-level cgroup file, or ``None`` outside a Slurm job or when it is not visible.
    """
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id.isdigit():
        return None
    candidates = (
        pathlib.Path("/sys/fs/cgroup/system.slice/slurmstepd.scope") / f"job_{job_id}" / name,
        pathlib.Path("/sys/fs/cgroup/slurmstepd.scope") / f"job_{job_id}" / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_int_file(path: pathlib.Path | None) -> int | None:
    """Read one integer cgroup counter, or ``None`` for a missing file or the ``max`` value.

    Args:
        path: Cgroup file to read, or ``None``.

    Returns:
        The integer value, or ``None`` when it is unavailable or unlimited.
    """
    if path is None:
        return None
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def gpu_samples() -> list[dict[str, str]]:
    """Return one timed utilization and memory record per visible GPU.

    Returns:
        Records with ``index``, ``name``, ``util_pct``, ``mem_used_mib``, and ``mem_total_mib``;
        empty when ``nvidia-smi`` is unavailable or fails.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    records: list[dict[str, str]] = []
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        index, name, util, used, total = parts
        records.append(
            {
                "index": index,
                "name": name,
                "util_pct": util,
                "mem_used_mib": used,
                "mem_total_mib": total,
            }
        )
    return records


def sample_resources(path: pathlib.Path, *, started_monotonic: float | None = None) -> None:
    """Append one timed CPU, job-memory, and GPU sample to a CSV file.

    The header is written on first use. Each visible GPU is one row; without a GPU the GPU
    columns are blank. Memory counters are read at job level when the job cgroup is visible.

    Args:
        path: CSV file that receives the samples.
        started_monotonic: ``time.monotonic()`` at run start; ``elapsed_s`` is blank when omitted.
    """
    elapsed = "" if started_monotonic is None else f"{time.monotonic() - started_monotonic:.1f}"
    cpus = os.environ.get("SLURM_CPUS_ON_NODE") or str(len(os.sched_getaffinity(0)))
    job_id = os.environ.get("SLURM_JOB_ID", "")
    limit = _read_int_file(job_memory_file("memory.max"))
    current = _read_int_file(job_memory_file("memory.current"))
    if current is None:
        current = _read_int_file(cgroup_memory_file("memory.current"))
    peak = _read_int_file(job_memory_file("memory.peak"))
    if peak is None:
        peak = _read_int_file(cgroup_memory_file("memory.peak"))

    def cell(value: int | None) -> str:
        """Render an optional sample as a table cell, leaving unknown values blank.

        Args:
            value: Sample value, or ``None`` when it was not measured.

        Returns:
            The value as text, or an empty string when it is unknown.
        """
        return "" if value is None else str(value)

    load = f"{os.getloadavg()[0]:.2f}"
    gpus = gpu_samples()
    gpu_cells: list[list[str]] = [
        [g["index"], g["name"], g["util_pct"], g["mem_used_mib"], g["mem_total_mib"]] for g in gpus
    ] or [["", "", "", "", ""]]
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(RESOURCE_SAMPLE_HEADER)
        now = utc()
        for gpu_cell in gpu_cells:
            writer.writerow(
                [
                    now,
                    elapsed,
                    job_id,
                    cpus,
                    load,
                    cell(limit),
                    cell(current),
                    cell(peak),
                    *gpu_cell,
                ]
            )
        f.flush()


def _number_column(rows: list[dict[str, str]], key: str) -> list[float]:
    """Return the numeric values of one CSV column, skipping blanks and non-numeric markers.

    ``nvidia-smi`` writes ``[N/A]`` for a field a MIG slice does not report, such as utilization.

    Args:
        rows: Parsed resource rows.
        key: Column name.

    Returns:
        The parsed values in row order.
    """
    values: list[float] = []
    for row in rows:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            continue
    return values


def summarize_resource_samples(path: pathlib.Path) -> dict[str, Any]:
    """Summarize a resource CSV into run-level CPU, memory, GPU, and time figures.

    Args:
        path: Resource CSV written by :func:`sample_resources`.

    Returns:
        Summary fields; ``samples`` is zero and the rest absent when no sample exists.
    """
    if not path.is_file():
        return {"samples": 0}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"samples": 0}
    utcs = [row["timestamp_utc"] for row in rows]
    util = _number_column(rows, "gpu_util_pct")
    elapsed = _number_column(rows, "elapsed_s")
    limit = _number_column(rows, "job_mem_limit_bytes")
    current = _number_column(rows, "job_mem_current_bytes")
    peak = _number_column(rows, "job_mem_peak_bytes")
    gpu_mem = _number_column(rows, "gpu_mem_used_mib")
    gpu_total = _number_column(rows, "gpu_mem_total_mib")
    gpu_name = next((row["gpu_name"] for row in rows if row["gpu_name"]), None)
    cpus = rows[0]["cpus_allocated"]
    return {
        "samples": len(set(utcs)),
        "first_utc": utcs[0],
        "last_utc": utcs[-1],
        "elapsed_s": max(elapsed) if elapsed else None,
        "cpus_allocated": int(float(cpus)) if cpus else None,
        "job_mem_limit_bytes": int(limit[-1]) if limit else None,
        "job_mem_current_max_bytes": int(max(current)) if current else None,
        "job_mem_peak_max_bytes": int(max(peak)) if peak else None,
        "load_1m_max": max(_number_column(rows, "load_1m"), default=None),
        "gpu_name": gpu_name,
        "gpu_util_pct_mean": round(statistics.fmean(util), 2) if util else None,
        "gpu_util_pct_max": max(util) if util else None,
        "gpu_mem_used_mib_max": max(gpu_mem) if gpu_mem else None,
        "gpu_mem_total_mib": int(gpu_total[-1]) if gpu_total else None,
    }


def write_resource_summary(path: pathlib.Path) -> pathlib.Path:
    """Write the run-level summary next to a resource CSV as ``resources_summary.json``.

    Args:
        path: Resource CSV written by :func:`sample_resources`.

    Returns:
        Path of the written JSON file.
    """
    target = path.with_name("resources_summary.json")
    target.write_text(
        json.dumps(summarize_resource_samples(path), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
