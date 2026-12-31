"""Verify sequential training-prefix telemetry using isolated callback samples."""

import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from qrl.studio.governance import _job_measurements, _measured_operations


class StudioProgressTests(unittest.TestCase):
    def test_sequential_seeds_report_only_the_active_training_prefix(self):
        now = datetime.now(UTC)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scope = root / "outputs/campaign"
            job = {
                "status": "running",
                "worker_process": {"status": "running"},
                "kind": "train",
                "required_outputs": [str(scope)],
                "target_steps": 100,
                "target_seeds": [42, 43, 44],
            }

            def sample(seed: int, stage: str, steps: int, *, run: str = "run") -> Path:
                path = scope / run / "seeds" / f"seed{seed}" / "model/training_progress.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "schema": "training-progress-v1",
                            "seed": seed,
                            "stage": stage,
                            "steps": steps,
                            "target_steps": 100,
                            "previous_steps": 10,
                            "observed_at_utc": now.isoformat(),
                            "previous_at_utc": (now - timedelta(seconds=10)).isoformat(),
                        }
                    )
                )
                return path

            sample(42, "training", 20)
            _, progress = _job_measurements(root, [job])
            measured = _measured_operations(now, None, progress)["training_progress"]
            self.assertEqual(measured["eta_seconds"], 80)
            self.assertEqual(measured["eta_scope"], "active_seed_training")
            self.assertEqual(
                (measured["seed"], measured["completed_seeds"], measured["total_seeds"]), (42, 0, 3)
            )

            sample(42, "training_complete", 100)
            sample(43, "training", 40)
            _, progress = _job_measurements(root, [job])
            measured = _measured_operations(now, None, progress)["training_progress"]
            self.assertEqual((measured["seed"], measured["completed_seeds"]), (43, 1))
            self.assertEqual(measured["eta_seconds"], 20)
            self.assertIsNone(
                _measured_operations(now + timedelta(seconds=31), None, progress)[
                    "training_progress"
                ]["eta_seconds"]
            )

            sample(44, "training", 20, run="other")
            self.assertIsNone(_job_measurements(root, [job])[1])

    def test_incomplete_or_out_of_order_prefix_is_unknown(self):
        now = datetime.now(UTC)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scope = root / "outputs/campaign"
            path = scope / "run/seeds/seed43/model/training_progress.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "schema": "training-progress-v1",
                        "seed": 43,
                        "stage": "training",
                        "steps": 20,
                        "target_steps": 100,
                        "observed_at_utc": now.isoformat(),
                    }
                )
            )
            job = {
                "status": "running",
                "worker_process": {"status": "running"},
                "kind": "train",
                "required_outputs": [str(scope)],
                "target_steps": 100,
                "target_seeds": [42, 43],
            }
            self.assertIsNone(_job_measurements(root, [job])[1])
            self.assertEqual(_job_measurements(root, [job | {"status": "queued"}]), (None, None))
