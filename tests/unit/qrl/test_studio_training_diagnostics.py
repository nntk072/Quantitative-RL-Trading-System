"""Check job-scoped diagnostic artifacts without fitting a model."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast

from qrl.studio.telemetry import load_job_training_diagnostics

from learning.rl.callbacks import ProgressLoggerCallback


class StudioTrainingDiagnosticsTests(unittest.TestCase):
    def test_callback_and_diagnostics_are_scoped_and_prefix_is_separate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scope = root / "outputs/fit"
            model = scope / "run/seeds/seed42/model"
            callback = ProgressLoggerCallback(
                model / "training_log.csv", live_seed=42, target_steps=100
            )
            callback.model = cast(
                Any, SimpleNamespace(device="cuda:0", logger=SimpleNamespace(name_to_value={}))
            )
            callback.num_timesteps = 20
            callback._on_rollout_end()
            (model / "learning_diagnostics.csv").write_text(
                "timestep,rollout/reward_mean,advantages/mean,action/saturation_fraction\n"
                "20,1.5,nan,0.2\n40,2.5,0.1,0.3\n"
            )
            (model / "dashboard_train_prefix_evaluations.jsonl").write_text(
                json.dumps(
                    {
                        "role": "training_prefix_monitor",
                        "timestep": 20,
                        "return_pct": 1.2,
                        "sharpe": None,
                        "max_drawdown": 0.1,
                    }
                )
                + "\n"
                + '{"role":"frozen_evaluation","timestep":30}\n'
                + "incomplete"
            )
            job = {"kind": "train", "required_outputs": [str(scope)], "target_seeds": [42]}
            result = load_job_training_diagnostics(root, job)
            self.assertEqual(result["evaluation"], "separate")
            self.assertEqual(len(result["runs"]), 1)
            run = result["runs"][0]
            self.assertEqual((run["seed"], run["device_actual"]), (42, "cuda:0"))
            self.assertEqual(run["diagnostics"][0]["advantages/mean"], None)
            self.assertEqual(run["diagnostics"][-1]["timestep"], 40)
            self.assertEqual(
                run["training_prefix_monitor"],
                [{"timestep": 20.0, "return_pct": 1.2, "sharpe": None, "max_drawdown": 0.1}],
            )
            self.assertEqual(
                load_job_training_diagnostics(root, job | {"target_seeds": [43]})["runs"], []
            )
            self.assertEqual(
                load_job_training_diagnostics(root, job | {"kind": "evaluate"})["runs"], []
            )
            self.assertEqual(
                load_job_training_diagnostics(root, job | {"required_outputs": ["../outside"]})[
                    "runs"
                ],
                [],
            )

    def test_large_files_are_bounded_and_unknown_device_stays_unknown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "outputs/fit/run/model"
            model.mkdir(parents=True)
            (model / "training_progress.json").write_text(
                json.dumps({"schema": "training-progress-v1", "seed": 42})
            )
            (model / "learning_diagnostics.csv").write_text(
                "timestep,rollout/reward_mean\n" + "".join(f"{i},1\n" for i in range(30000))
            )
            result = load_job_training_diagnostics(
                root, {"kind": "train", "required_outputs": ["outputs/fit"], "target_seeds": [42]}
            )["runs"][0]
            self.assertIsNone(result["device_actual"])
            self.assertEqual(len(result["diagnostics"]), 20)
            self.assertEqual(result["diagnostics"][-1]["timestep"], 29999)


if __name__ == "__main__":
    unittest.main()
