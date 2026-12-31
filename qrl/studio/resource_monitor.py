"""Observe host GPU utilization while a Studio-managed training worker runs."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from math import isfinite
from threading import Event, Lock, Thread
from typing import Any

log = logging.getLogger(__name__)


class HostGpuMonitor:
    """Sample host-wide device utilization without blocking the training worker."""

    def __init__(
        self,
        interval_seconds: float,
        *,
        sampler: Callable[[], tuple[list[int], list[int]]] | None = None,
    ) -> None:
        """Configure sampling using the registered resource interval.

        Args:
            interval_seconds: Positive interval between observations.
            sampler: Optional device sampler for isolated tests.
        """
        if not isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("GPU sampling interval must be positive and finite")
        self._interval = interval_seconds
        self._sampler = sampler
        self._stop = Event()
        self._lock = Lock()
        self._latest: dict[str, Any] | None = None
        self._thread = Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Start the background observer."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the observer and wait for an in-flight device query to finish."""
        self._stop.set()
        self._thread.join(timeout=6)

    def latest(self) -> dict[str, Any] | None:
        """Return the most recent observation, if one was available.

        Returns:
            Most recent GPU observation, or None before a sample is available.
        """
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def _run(self) -> None:
        """Collect device-wide averages until the worker stops."""
        if self._sampler is None:
            from compute.slurm.resources import gpu_sample

            sampler = gpu_sample
        else:
            sampler = self._sampler
        while not self._stop.is_set():
            try:
                utilizations, _ = sampler()
            except (OSError, ValueError, subprocess.SubprocessError):
                log.warning("GPU observation failed", exc_info=True)
                utilizations = []
            valid = [value for value in utilizations if type(value) is int and 0 <= value <= 100]
            observation = (
                {
                    "observed_at_utc": datetime.now(UTC).isoformat(),
                    "value_pct": sum(valid) / len(valid),
                    "source": "nvidia-smi",
                    "scope": "host_device_average",
                    "max_age_seconds": max(30.0, 2 * self._interval),
                }
                if valid
                else None
            )
            with self._lock:
                self._latest = observation
            self._stop.wait(self._interval)
