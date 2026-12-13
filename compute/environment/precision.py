"""Hardware-aware mixed precision and accelerator setup policy."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from compute.environment.capabilities import discover_device_capabilities


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Convert a device hint into a ``torch.device``.

    Args:
        device: Torch device or string; ``None`` or ``auto`` selects CUDA when available, else CPU.

    Returns:
        The resolved device.

    Raises:
        ValueError: If ``device`` is not a valid torch device.
    """
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid device value {device!r}") from exc


def get_autocast_dtype(
    device: str | torch.device | None = None, override: str = "auto"
) -> torch.dtype | None:
    """Choose the encoder autocast dtype for a CUDA device.

    ``auto`` keeps the device default: fp16 for pre-Ampere GPUs and bf16 when a newer GPU
    supports it. ``fp16``, ``bf16`` and ``fp32`` (no autocast) are explicit GPU-specific
    overrides from ``compute.autocast_dtype``.

    Args:
        device: Device hint; non-CUDA devices never autocast.
        override: One of auto, fp16, bf16, fp32.

    Returns:
        The autocast dtype, or None for no autocast.

    Raises:
        ValueError: If ``override`` is not one of the accepted values or ``device`` is invalid.
    """
    if override not in ("auto", "fp16", "bf16", "fp32"):
        raise ValueError(
            f"compute.autocast_dtype must be auto, fp16, bf16 or fp32, got {override!r}"
        )
    resolved = _resolve_device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    if override == "fp32":
        return None
    if override == "fp16":
        return torch.float16
    if override == "bf16":
        return torch.bfloat16
    capabilities = discover_device_capabilities(str(resolved))
    if capabilities.compute_capability is not None and capabilities.compute_capability[0] < 8:
        return torch.float16
    if capabilities.supports_bfloat16:
        return torch.bfloat16
    return torch.float16


def get_autocast_context(
    device: str | torch.device | None = None,
    *,
    dtype: torch.dtype | None = None,
    enabled: bool | None = None,
) -> AbstractContextManager[Any]:
    """Return the selected accelerator autocast context, or a CPU no-op.

    Args:
        device: Device hint; non-CUDA devices get a no-op context.
        dtype: Autocast dtype; defaults to the device choice from ``get_autocast_dtype``.
        enabled: Pass ``False`` to force a no-op context.

    Returns:
        A ``torch.autocast`` context for CUDA, otherwise ``nullcontext``.
    """
    resolved = _resolve_device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available() or enabled is False:
        return nullcontext()
    chosen_dtype = dtype or get_autocast_dtype(resolved)
    if chosen_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=chosen_dtype, enabled=True)


def configure_accelerator_for_training(
    device_hint: str | torch.device | None = None, *, cudnn_benchmark: bool = True
) -> None:
    """Configure allocator and backend kernels before PPO's first GPU allocation.

    Sets ``PYTORCH_CUDA_ALLOC_CONF`` (non-ROCm, only if unset) and, on CUDA
    devices of compute capability 8 or higher, enables TF32 matmul and cuDNN.
    Mutates process-global environment and ``torch.backends`` state. CPU hints
    return without changes.

    Args:
        device_hint: Device hint; CPU returns without configuration.
        cudnn_benchmark: Value assigned to ``torch.backends.cudnn.benchmark`` on CUDA.
    """
    if isinstance(device_hint, torch.device) and device_hint.type == "cpu":
        return
    if isinstance(device_hint, str) and device_hint.lower() == "cpu":
        return
    is_rocm = torch.version.hip is not None
    if not is_rocm:
        # Must be set before the first CUDA allocation; the caching allocator reads it once.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    resolved = _resolve_device(device_hint)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return

    capabilities = discover_device_capabilities(str(resolved))
    if capabilities.accelerator_backend == "cuda" and (
        capabilities.compute_capability is not None and capabilities.compute_capability[0] >= 8
    ):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


def configure_cuda_for_training(
    device_hint: str | torch.device | None = None, *, cudnn_benchmark: bool = True
) -> None:
    """Backward-compatible alias for ``configure_accelerator_for_training``.

    Args:
        device_hint: Device hint forwarded unchanged.
        cudnn_benchmark: Forwarded unchanged.
    """
    configure_accelerator_for_training(device_hint, cudnn_benchmark=cudnn_benchmark)


__all__ = [
    "configure_accelerator_for_training",
    "configure_cuda_for_training",
    "get_autocast_context",
    "get_autocast_dtype",
]
