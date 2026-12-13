"""Backend-neutral compute capabilities and workload requests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class DeviceCapabilities:
    """Describe the hardware and numeric features available to a workload."""

    architecture: str
    accelerator_kind: str | None
    accelerator_count: int
    accelerator_memory_bytes: int | None
    supports_bfloat16: bool
    accelerator_backend: str | None = None
    device_name: str | None = None
    compute_capability: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    """Declare CPU, memory, time, and accelerator requirements for a job."""

    cpu_count: int
    host_memory_bytes: int
    walltime_seconds: int
    accelerator_kind: str | None = None
    accelerator_count: int = 0

    def __post_init__(self) -> None:
        """Reject non-positive CPU, memory, or walltime and inconsistent accelerator fields.

        Raises:
            ValueError: If CPU, memory, or walltime is not positive, the accelerator
                count is negative, or a nonzero count has no accelerator kind.
        """
        if self.cpu_count <= 0 or self.host_memory_bytes <= 0 or self.walltime_seconds <= 0:
            raise ValueError("resource profile CPU, memory, and walltime values must be positive")
        if self.accelerator_count < 0:
            raise ValueError("accelerator count must be nonnegative")
        if self.accelerator_count and not self.accelerator_kind:
            raise ValueError("accelerator kind is required when accelerator count is nonzero")


@dataclass(frozen=True, slots=True)
class JobSpec:
    """Package a command, execution directory, environment, and resource request."""

    command: tuple[str, ...]
    resources: ResourceProfile
    working_directory: str
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        """Require a non-empty command and working directory.

        Raises:
            ValueError: If the command or working directory is empty.
        """
        if not self.command or not self.working_directory:
            raise ValueError("job command and working directory are required")


class ExecutionBackend(Protocol):
    """Submit a semantic workload through a local, Slurm, or cloud adapter."""

    def submit(self, job: JobSpec) -> str:
        """Submit a job specification to the selected execution backend.

        Args:
            job: Command and resources to execute.

        Returns:
            Backend identifier for the submitted job.
        """
        ...


__all__ = ["DeviceCapabilities", "ExecutionBackend", "JobSpec", "ResourceProfile"]
