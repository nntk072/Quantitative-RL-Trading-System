"""Verify Studio GPU observations without querying hardware."""

import time
import unittest
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from qrl.studio.governance import _job_measurements, _measured_operations
from qrl.studio.jobs import StudioJob, StudioJobManager
from qrl.studio.resource_monitor import HostGpuMonitor


class StudioResourceMonitorTests(unittest.TestCase):
    def test_device_average_and_failure_are_observed(self) -> None:
        results = iter((([20, 80], [1, 2]), ([], [])))

        def sample() -> tuple[list[int], list[int]]:
            result = next(results)
            if not result[0]:
                monitor._stop.set()
            return result

        monitor = HostGpuMonitor(0.001, sampler=sample)
        monitor._run()
        self.assertIsNone(monitor.latest())
        monitor = HostGpuMonitor(30, sampler=lambda: ([20, 80], [1, 2]))
        monitor.start()
        try:
            deadline = time.monotonic() + 2
            while monitor.latest() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            observed = monitor.latest()
            self.assertIsNotNone(observed)
            assert observed is not None
            self.assertEqual(observed["value_pct"], 50)
            self.assertEqual(observed["scope"], "host_device_average")
            now = datetime.now(UTC)
            self.assertEqual(
                _measured_operations(now, observed, None)["gpu_utilization"]["status"], "measured"
            )
            self.assertEqual(
                _measured_operations(now + timedelta(seconds=61), observed, None)[
                    "gpu_utilization"
                ]["status"],
                "unknown",
            )
        finally:
            monitor.stop()

    def test_worker_lifecycle_scopes_observations(self) -> None:
        observation = {
            "scope": "host_device_average",
            "source": "nvidia-smi",
            "value_pct": 45,
            "observed_at_utc": datetime.now(UTC).isoformat(),
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StudioJobManager(root)
            job = StudioJob(
                job_id="fixture", kind="train", command=["fake"], gpu_sample_interval_seconds=30
            )
            manager._jobs[job.job_id] = job

            def output() -> Iterator[str]:
                gpu, _ = _job_measurements(root, manager.list_jobs())
                self.assertEqual(gpu, observation)
                yield "done\n"

            process = SimpleNamespace(stdout=output(), pid=123, poll=lambda: None, wait=lambda: 0)
            with (
                patch("qrl.studio.jobs.subprocess.Popen", return_value=process),
                patch("qrl.studio.jobs.HostGpuMonitor") as monitor,
            ):
                monitor.return_value.latest.return_value = observation
                manager._run_job(job)
                monitor.assert_called_once_with(30)
                monitor.return_value.start.assert_called_once()
                monitor.return_value.stop.assert_called_once()
            self.assertEqual((job.exit_code, job.status), (0, "incomplete"))
            self.assertEqual(_job_measurements(root, manager.list_jobs()), (None, None))

    def test_registered_worker_observes_sampler_output(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StudioJobManager(root)
            job = StudioJob(
                job_id="fixture", kind="train", command=["fake"], gpu_sample_interval_seconds=30
            )
            manager._jobs[job.job_id] = job

            def output() -> Iterator[str]:
                deadline = time.monotonic() + 2
                gpu = None
                while gpu is None and time.monotonic() < deadline:
                    gpu, _ = _job_measurements(root, manager.list_jobs())
                    time.sleep(0.005)
                self.assertIsNotNone(gpu)
                assert gpu is not None
                self.assertEqual((gpu["value_pct"], gpu["scope"]), (50, "host_device_average"))
                yield "done\n"

            process = SimpleNamespace(stdout=output(), pid=123, poll=lambda: None, wait=lambda: 0)
            with (
                patch("qrl.studio.jobs.subprocess.Popen", return_value=process),
                patch(
                    "compute.slurm.resources.gpu_sample", return_value=([25, 75], [1, 2])
                ) as sampler,
            ):
                manager._run_job(job)
                sampler.assert_called_once()
            self.assertEqual((job.exit_code, job.status), (0, "incomplete"))
            self.assertEqual(_job_measurements(root, manager.list_jobs()), (None, None))

    def test_invalid_intervals_are_rejected(self) -> None:
        for interval in (0, -1, float("inf"), float("nan")):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                HostGpuMonitor(interval)
