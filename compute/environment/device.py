"""Shared PyTorch device resolution and CUDA throughput knobs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_GiB = 1024**3
# SubprocVecEnv workers import torch and copy the full feature/environment
# state. Steady-state 32-worker RSS was ~2.4 GiB/worker, but forkserver pickle
# spawn peaks higher: 64 workers @ 256G Slurm OOM'd mid-unpickle on the PO3
# full feature matrix. Plan at 4 GiB/worker so 256G caps at 32 and 512G fits 64.
# Keep the frames-path allowance conservative. The bundle path measured about
# 90 MiB/worker on the full train split; 128 MiB retains headroom.
_WORKER_RAM_BYTES = 4 * _GiB
_BUNDLE_WORKER_RAM_BYTES = 128 * 1024**2
_RAM_HEADROOM_BYTES = int(1.5 * _GiB)
# Main process holds the policy, Adam states, and the source env (~3 GiB observed).
_PARENT_RAM_BYTES = 3 * _GiB
# Host-RAM rollout tiers for 141G-class GPUs (H200/GH200): 32 / 64 / 128 workers.
_N_ENVS_RAM_TIERS: tuple[tuple[int, int], ...] = (
    (520 * _GiB, 128),
    (280 * _GiB, 64),
    (0, 32),
)


def get_device(config_device: str | None = None) -> torch.device:
    """Resolve the torch device to use.

    Args:
        config_device: Optional device hint from config. Accepted values:

            * ``None`` or ``"auto"`` — pick CUDA if available, else CPU.
            * ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"cuda:1"``, ... — use as-is.
            * Any other string raises ``ValueError``.

    Returns:
        torch.device:
    """
    if not config_device or config_device.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        return torch.device(config_device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid device value {config_device!r}") from exc


def suggest_n_envs(
    *,
    requested: int,
    total_ram_bytes: int,
    available_ram_bytes: int,
    cpu_count: int,
    vram_bytes: int | None,
    worker_ram_bytes: int | None = None,
) -> int:
    """Pick a SubprocVecEnv width that fits RAM (power of two).

    ``requested <= 1`` is left as DummyVecEnv. Otherwise the value is scaled
    up toward the GPU target, then capped by the effective allocation's free
    RAM after headroom.
    ``cpu_count`` is retained for API compatibility, but CPU allocation is not
    used as a hard worker cap because environment workers can safely share the
    allocated CPUs while the memory cap remains the OOM safeguard.

    Args:
        requested: ``cfg.env.n_envs`` before scaling.
        total_ram_bytes: Host MemTotal.
        available_ram_bytes: Host MemAvailable (leaves other processes alone).
        cpu_count: Logical CPUs.
        vram_bytes: GPU VRAM, or ``None`` on CPU (do not scale up).
        worker_ram_bytes: Optional measured memory estimate for each environment worker.

    Returns:
        int:
    """
    if requested <= 1:
        return 1

    # Required allocation ~= parent + headroom + (workers * worker estimate).
    # The power-of-two result is the largest rollout width that satisfies it.
    per_worker_ram = _WORKER_RAM_BYTES if worker_ram_bytes is None else worker_ram_bytes
    max_from_avail = max(
        1,
        (available_ram_bytes - _RAM_HEADROOM_BYTES - _PARENT_RAM_BYTES) // per_worker_ram,
    )
    gpu_target = (
        requested if vram_bytes is None else _gpu_n_envs_target(vram_bytes, available_ram_bytes)
    )
    cap = min(max_from_avail, gpu_target)
    target = min(max(requested, gpu_target), cap)
    return _floor_power_of_two(max(1, target))


def suggest_n_steps(*, current: int, vram_bytes: int | None) -> int:
    """Grow the PPO rollout so A100-class cards get larger update buffers.

    Args:
        current: Numeric value used for the current.
        vram_bytes: Vram bytes used by the operation described above.

    Returns:
        Numeric result returned by ``suggest_n_steps``.
    """
    if vram_bytes is None:
        return current
    if vram_bytes >= 35 * _GiB:
        return max(current, 8192)
    if vram_bytes >= 16 * _GiB:
        return max(current, 4096)
    return current


def suggest_batch_size(
    *,
    current: int,
    n_steps: int,
    n_envs: int,
    vram_bytes: int | None,
    arch: str,
) -> int:
    """Raise minibatch size to fill VRAM; result always divides the rollout.

    Args:
        current: Configured ``batch_size`` (lower bound when it still divides).
        n_steps: PPO ``n_steps`` *before* dividing by ``n_envs``.
        n_envs: Parallel env count after RAM capping.
        vram_bytes: GPU VRAM, or ``None`` to keep ``current`` (CPU).
        arch: Encoder name; ``transformer`` is treated as the heavy model.

    Returns:
        int:
    """
    rollout = n_steps if n_envs <= 1 else max(1, n_steps // n_envs) * n_envs
    if vram_bytes is None or rollout <= 0:
        return min(current, max(1, rollout or current))

    heavy = arch == "transformer"
    if vram_bytes >= 70 * _GiB:
        want = 8192 if heavy else 4096
    elif vram_bytes >= 35 * _GiB:
        want = 4096 if heavy else 2048
    elif vram_bytes >= 16 * _GiB:
        want = 2048 if heavy else 1024
    elif vram_bytes >= 8 * _GiB:
        want = 1024 if heavy else 512
    else:
        # 6 GB laptop: 12-layer transformer + Adam barely fits.
        want = 512 if heavy else 1024
    want = min(max(current, want), rollout)
    return _largest_divisor_pow2(rollout, want)


def suggest_n_epochs(*, current: int, has_cuda: bool) -> int:
    """More PPO epochs per rollout keeps the GPU busy while envs catch up.

    Args:
        current: Numeric value used for the current.
        has_cuda: Whether to enable or require the has cuda.

    Returns:
        Numeric result returned by ``suggest_n_epochs``.
    """
    if not has_cuda:
        return current
    return max(current, 15)


def scale_training_cfg(
    cfg: Any,
    device: torch.device,
    arch: str,
    *,
    preserve_ppo_geometry: bool = False,
) -> None:
    """Mutate ``cfg`` in place with RAM/VRAM-aware PPO/SAC throughput settings.

    Research comparisons can preserve their declared PPO geometry. In that
    mode, reject an environment count that exceeds the estimated memory
    capacity rather than silently changing the comparison arm.

    Args:
        cfg: Run configuration used by this operation.
        device: Compute device on which to perform the operation.
        arch: Text or path value identifying the arch.
        preserve_ppo_geometry: Whether to enable or require the preserve ppo geometry.
    """
    total_ram, avail_ram = _granted_memory()
    cpu_count = _read_cgroup_cpu_count() or _read_slurm_cpu_limit() or _affinity_cpu_count()
    vram: int | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        vram = int(torch.cuda.get_device_properties(idx).total_memory)

    requested = int(getattr(cfg.get("env", {}), "n_envs", 1))
    data_source = str(getattr(cfg.get("env", {}), "data_source", "frames"))
    worker_ram = _BUNDLE_WORKER_RAM_BYTES if data_source == "bundle" else _WORKER_RAM_BYTES
    n_envs = suggest_n_envs(
        requested=requested,
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        cpu_count=cpu_count,
        vram_bytes=vram,
        worker_ram_bytes=worker_ram,
    )
    if preserve_ppo_geometry:
        max_envs_env = os.environ.get("QUANT_RL_MAX_N_ENVS")
        configured_cap = (
            _floor_power_of_two(max(1, int(max_envs_env)))
            if max_envs_env is not None
            else requested
        )
        if n_envs < requested or configured_cap < requested:
            estimated_cap = min(n_envs, configured_cap)
            raise ValueError(
                f"requested n_envs={requested} exceeds the estimated memory "
                f"capacity of {estimated_cap}; choose an allocation that fits the exact "
                "quality-experiment PPO geometry"
            )
        return
    max_envs_env = os.environ.get("QUANT_RL_MAX_N_ENVS")
    if max_envs_env is not None:
        n_envs = min(n_envs, max(1, int(max_envs_env)))
        n_envs = _floor_power_of_two(max(1, n_envs))
    cfg.env.n_envs = n_envs

    n_steps = suggest_n_steps(current=int(cfg.ppo.n_steps), vram_bytes=vram)
    cfg.ppo.n_steps = n_steps
    cfg.ppo.n_epochs = suggest_n_epochs(
        current=int(cfg.ppo.n_epochs), has_cuda=device.type == "cuda"
    )
    cfg.ppo.batch_size = suggest_batch_size(
        current=int(cfg.ppo.batch_size),
        n_steps=n_steps,
        n_envs=n_envs,
        vram_bytes=vram,
        arch=arch,
    )
    # SAC updates from a replay buffer; its minibatch is independent of PPO's
    # rollout geometry. Keep the explicit SAC setting instead of inflating it
    # to fill VRAM based on PPO's (n_steps * n_envs) batch. Large automatic
    # SAC batches can multiply update cost and make fixed-step experiment runs
    # impractical without improving the environment-step budget.


def _gpu_n_envs_target(vram_bytes: int, available_ram_bytes: int) -> int:
    """VRAM class ceiling, with host-RAM tiers on datacenter GPUs.

    Args:
        vram_bytes: Numeric value used for the vram bytes.
        available_ram_bytes: Numeric value used for the available ram bytes.

    Returns:
        Numeric result returned by ``_gpu_n_envs_target``.
    """
    if vram_bytes >= 70 * _GiB:
        for min_ram, target in _N_ENVS_RAM_TIERS:
            if available_ram_bytes >= min_ram:
                return target
        return 32
    if vram_bytes >= 35 * _GiB:
        return 16
    if vram_bytes >= 8 * _GiB:
        return 8
    return 8


def _floor_power_of_two(n: int) -> int:
    """Process power of two.

    Args:
        n: Numeric value used for the n.

    Returns:
        Numeric result returned by ``_floor_power_of_two``.
    """
    p = 1
    while p * 2 <= n:
        p *= 2
    return p


def _largest_divisor_pow2(rollout: int, cap: int) -> int:
    """Process divisor pow2.

    Args:
        rollout: Numeric value used for the rollout.
        cap: Numeric value used for the cap.

    Returns:
        Numeric result returned by ``_largest_divisor_pow2``.
    """
    best = 1
    cand = 1
    while cand <= cap:
        if rollout % cand == 0:
            best = cand
        cand *= 2
    return best


def _granted_memory() -> tuple[int, int]:
    """Return ``(total, available)`` RAM bytes from the cgroup or Slurm limit only.

    Host ``MemTotal``/``MemAvailable`` is never used as capacity: it describes the
    whole node, not this job. With no visible limit both values are ``0``, which
    makes ``suggest_n_envs`` admit a single environment worker (fail closed).

    Returns:
        ``(total_bytes, available_bytes)`` for this process's granted memory.
    """
    limits: list[int] = []
    available: int | None = None
    cgroup_memory = _read_cgroup_memory_limit()
    if cgroup_memory is not None:
        limit, current = cgroup_memory
        limits.append(limit)
        available = max(0, limit - current)
    slurm_memory = _read_slurm_memory_limit()
    if slurm_memory is not None:
        limits.append(slurm_memory)
        available = slurm_memory if available is None else min(available, slurm_memory)
    if not limits or available is None:
        return 0, 0
    total = min(limits)
    return total, min(total, available)


def _affinity_cpu_count() -> int:
    """Return the CPUs this process may run on; never the host's total CPU count.

    Returns:
        Size of the scheduler affinity mask, at least one.
    """
    return max(1, len(os.sched_getaffinity(0)))


def _read_cgroup_memory_limit() -> tuple[int, int] | None:
    """Return the current cgroup memory limit and usage, when constrained.

    Slurm jobs are commonly constrained by cgroup v2 while ``/proc/meminfo``
    still exposes the whole node.  Prefer the cgroup limit so worker scaling
    cannot exceed the job allocation.

    Returns:
        Values returned by ``_read_cgroup_memory_limit``, in the declared order.
    """
    candidates = [
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ),
    ]
    cgroup_dir = _current_cgroup_dir()
    if cgroup_dir is not None:
        candidates.insert(
            0,
            (cgroup_dir / "memory.max", cgroup_dir / "memory.current"),
        )
        candidates.append(
            (
                cgroup_dir / "memory.limit_in_bytes",
                cgroup_dir / "memory.usage_in_bytes",
            )
        )
    for limit_path, current_path in candidates:
        try:
            limit_text = limit_path.read_text(encoding="utf-8").strip()
            current_text = current_path.read_text(encoding="utf-8").strip()
            if not limit_text or limit_text == "max":
                continue
            limit = int(limit_text)
            current = max(0, int(current_text))
        except (OSError, ValueError):
            continue
        if limit > 0:
            return limit, current
    return None


def _read_cgroup_cpu_count() -> int | None:
    """Return the CPU quota as a worker cap, when a quota is configured.

    Returns:
        Result of return the CPU quota as a worker cap, when a quota is configured.
    """
    paths = [Path("/sys/fs/cgroup/cpu.max")]
    cgroup_dir = _current_cgroup_dir()
    if cgroup_dir is not None:
        paths.insert(0, cgroup_dir / "cpu.max")
    for path in paths:
        try:
            quota, period = path.read_text(encoding="utf-8").split()
        except (OSError, ValueError):
            continue
        if quota == "max":
            continue
        try:
            return max(1, int(int(quota) / int(period)))
        except (ValueError, ZeroDivisionError):
            continue
    return None


def _current_cgroup_dir() -> Path | None:
    """Resolve this process's cgroup v2 directory, if available.

    Returns:
        Path returned by ``_current_cgroup_dir``.
    """
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            hierarchy, _, relative = line.partition("::")
            if not hierarchy and relative:
                return Path("/sys/fs/cgroup") / relative.lstrip("/")
    except OSError:
        pass
    return None


def _read_slurm_memory_limit() -> int | None:
    """Return a Slurm memory allocation in bytes, when exported by Slurm.

    Returns:
        Result of return a Slurm memory allocation in bytes, when exported by Slurm.
    """
    value = os.environ.get("SLURM_MEM_PER_NODE") or os.environ.get("SLURM_MEM_PER_CPU")
    if not value:
        return None
    try:
        suffix = value[-1].upper()
        if suffix in "KMGT":
            multiplier = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[suffix]
            number = float(value[:-1])
        else:
            # Slurm reports SLURM_MEM_PER_NODE/CPU in megabytes by default.
            multiplier = 1024**2
            number = float(value)
        return max(1, int(number * multiplier))
    except ValueError:
        return None


def _read_slurm_cpu_limit() -> int | None:
    """Return Slurm's allocated CPU count, when exported by Slurm.

    Returns:
        Result of return Slurm's allocated CPU count, when exported by Slurm.
    """
    value = os.environ.get("SLURM_CPUS_PER_TASK")
    try:
        return max(1, int(value)) if value else None
    except ValueError:
        return None
