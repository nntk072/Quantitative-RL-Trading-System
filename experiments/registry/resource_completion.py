"""Resource-sample producer: publish measured samples of one attempt.

Each sample holds the values a measurement actually produced. A value that is missing stays
``None``. A value that is negative, not finite, or out of range is refused, and nothing is written.
Where the samples come from decides what they mean: fixture samples exercise this code only; real
measurements are evidence only when taken inside an allocation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from training.configuration.variant_registry import RunIdentity, attempt_key

from .publish import publish_rows
from .records import Publication, RegistryLayout

RESOURCE_PRODUCER = "experiments.runs.resource_samples"
_MAX_BYTES = (1 << 63) - 1


@dataclass(frozen=True)
class ResourceSample:
    """One measured sample of an attempt.

    Attributes:
        sample_index: Zero-based position of the sample within the attempt.
        sampled_at: ISO 8601 timestamp of the sample, with a time zone.
        cpu_seconds: CPU seconds consumed so far, or None when not measured.
        peak_rss_bytes: Peak resident memory in bytes, or None when not measured.
        gpu_memory_bytes: GPU memory in bytes, or None when not measured.
    """

    sample_index: int
    sampled_at: str
    cpu_seconds: float | None
    peak_rss_bytes: int | None
    gpu_memory_bytes: int | None


def _check(sample: ResourceSample) -> None:
    """Refuse a sample whose values are impossible.

    Args:
        sample: Sample to check.

    Raises:
        ValueError: If a value is out of range or the timestamp is empty.
    """
    if sample.sample_index < 0:
        raise ValueError(f"sample_index must be non-negative, got {sample.sample_index}")
    if not sample.sampled_at.strip():
        raise ValueError(f"sample {sample.sample_index} has no timestamp")
    if sample.cpu_seconds is not None and (
        not math.isfinite(sample.cpu_seconds) or sample.cpu_seconds < 0
    ):
        raise ValueError(
            f"sample {sample.sample_index}: cpu_seconds must be finite and non-negative"
        )
    for name, value in (
        ("peak_rss_bytes", sample.peak_rss_bytes),
        ("gpu_memory_bytes", sample.gpu_memory_bytes),
    ):
        if value is not None and not 0 <= value <= _MAX_BYTES:
            raise ValueError(f"sample {sample.sample_index}: {name} is out of range")


def record_resource_samples(
    root: Path,
    *,
    identity: RunIdentity,
    attempt_number: int,
    samples: Sequence[ResourceSample],
) -> Publication:
    """Publish the samples of one attempt into the registry at ``root``.

    The attempt must already be published by the run-completion producer.

    Args:
        root: Registry root directory.
        identity: Registry identity of the run.
        attempt_number: One-based attempt number the samples belong to.
        samples: Samples in the order they were taken.

    Returns:
        The publication that was stored.

    Raises:
        ValueError: If there are no samples, indices repeat, or a value is impossible.
    """
    if not samples:
        raise ValueError("no resource samples to publish")
    indices = [sample.sample_index for sample in samples]
    if len(set(indices)) != len(indices):
        raise ValueError("resource sample indices must be unique within an attempt")
    for sample in samples:
        _check(sample)
    attempt = attempt_key(identity, attempt_number)
    rows = [
        {
            "attempt_id": attempt,
            "sample_index": sample.sample_index,
            "sampled_at": sample.sampled_at,
            "cpu_seconds": sample.cpu_seconds,
            "peak_rss_bytes": sample.peak_rss_bytes,
            "gpu_memory_bytes": sample.gpu_memory_bytes,
        }
        for sample in samples
    ]
    return publish_rows(RegistryLayout(root), RESOURCE_PRODUCER, {"resource_samples": rows})


__all__ = ["RESOURCE_PRODUCER", "ResourceSample", "record_resource_samples"]
