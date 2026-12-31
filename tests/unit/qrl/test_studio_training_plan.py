"""Exercise non-executing Studio drafts against the real training parser and config."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from omegaconf import OmegaConf
from qrl.studio.training_plan import preview_training_plan

from artifacts.identity import file_sha256
from artifacts.invariants import InvariantViolationError
from configuration.hashing import config_sha256, resolved_config_mapping
from training.cli_arguments import build_train_parser
from training.configuration.cli import load_merged_config


class StudioTrainingPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config").mkdir()
        self.candidate = self.root / "config/candidate.yaml"
        self.candidate.write_text(
            "ppo:\n  n_steps: 16\n  batch_size: 8\n  total_timesteps: 100\n  checkpoint_freq: 20\nsac:\n  batch_size: 7\nenv:\n  n_envs: 2\n"
        )
        self.catalog = patch(
            "qrl.studio.training_plan._load_study_catalog_cached",
            return_value={
                "studies": [
                    {"id": "fixture", "type": "empirical", "revision": "r1"},
                    {"id": "check", "type": "code_check"},
                ]
            },
        )
        self.catalog.start()
        self.addCleanup(self.catalog.stop)
        self.payload = {"study_id": "fixture", "config": "config/candidate.yaml", "seeds": [42, 43]}

    def test_parser_identity_and_fold_matrix(self):
        payload = self.payload | {
            "folds": [0, 1],
            "purge_bars": 61,
            "embargo_bars": 21,
            "label_horizon_bars": 3,
            "fold_steps": 80,
        }
        result = preview_training_plan(self.root, payload)
        args = build_train_parser().parse_args(
            [
                "--config",
                str(self.candidate),
                "--algo",
                "ppo",
                "--seeds",
                "42",
                "43",
                "--walk-forward",
                "--wf-splits",
                "2",
                "--purge-bars",
                "61",
                "--embargo-bars",
                "21",
                "--label-horizon-bars",
                "3",
                "--wf-steps",
                "80",
            ]
        )
        expected = OmegaConf.to_container(load_merged_config(args), resolve=True)
        self.assertEqual(result["config_sha256"], config_sha256(resolved_config_mapping(expected)))
        self.assertEqual(
            (result["rollout_steps"], result["batch_size"], result["environments"]), (16, 8, 2)
        )
        self.assertEqual((result["training_steps"], result["checkpoint_frequency"]), (100, 20))
        self.assertEqual(
            result["split_contract"],
            {
                "n_splits": 2,
                "purge_bars": 61,
                "embargo_bars": 21,
                "label_horizon_bars": 3,
                "fold_steps": 80,
            },
        )
        self.assertEqual(
            [(x["seed"], x["phase"], x["fold"]) for x in result["matrix"]],
            [
                (42, "main", None),
                (42, "walk_forward", 0),
                (42, "walk_forward", 1),
                (43, "main", None),
                (43, "walk_forward", 0),
                (43, "walk_forward", 1),
            ],
        )
        self.assertIsNone(result["device_actual"])
        self.assertEqual(result["baseline"]["status"], "unregistered")

    def test_sac_draft_uses_sac_settings_and_shared_budget(self):
        result = preview_training_plan(self.root, self.payload | {"algorithm": "sac"})
        self.assertEqual(result["batch_size"], 7)
        self.assertIsNone(result["rollout_steps"])
        self.assertEqual(result["execution"], "requires registered admission")
        self.assertEqual(result["checkpoint_frequency"], 20)
        self.assertIsNone(result["split_contract"])

    def test_parser_config_reaches_ppo_and_sac_constructors_without_fit(self):

        from gymnasium import spaces

        from learning.rl.agent import build_agent

        env = SimpleNamespace(
            observation_space=spaces.Dict(
                {
                    "seq": spaces.Box(-1, 1, shape=(10, 3)),
                    "account": spaces.Box(-1, 1, shape=(4,)),
                }
            ),
            action_space=spaces.Box(-1, 1, shape=(2,)),
        )
        for algo in ("ppo", "sac"):
            with self.subTest(algo=algo):
                args = build_train_parser().parse_args(
                    [
                        "--config",
                        str(self.candidate),
                        "--algo",
                        algo,
                        "--seeds",
                        "42",
                    ]
                )
                cfg = load_merged_config(args)
                model = SimpleNamespace(rollout_buffer=object(), replay_buffer=object())
                with (
                    patch("learning.rl.agent.build_vector_env", return_value=env),
                    patch("learning.rl.agent.PPO", return_value=model) as ppo,
                    patch("learning.rl.agent.SAC", return_value=model) as sac,
                    patch("learning.rl.agent.persist_action_schema"),
                    patch("learning.rl.agent._finalize_cuda_policy", side_effect=lambda m, *_: m),
                    patch("learning.rl.rollout_buffer.install_single_copy_add"),
                    patch("learning.rl.rollout_buffer.install_pinned_rollout_obs"),
                    patch("learning.rl.rollout_buffer.install_single_copy_replay_add"),
                ):
                    self.assertIs(build_agent(env, cfg, algo=algo, device="cpu", seed=42), model)
                constructor = ppo if algo == "ppo" else sac
                constructor.assert_called_once()
                self.assertEqual(
                    constructor.call_args.kwargs["batch_size"], 8 if algo == "ppo" else 7
                )
                self.assertEqual(constructor.call_args.kwargs["seed"], 42)
                if algo == "ppo":
                    self.assertEqual(constructor.call_args.kwargs["n_steps"], 16)

    def test_registered_walk_forward_visits_every_seed_without_training(self):
        import sys

        from training.runner import training

        args = SimpleNamespace(registered_study_id="study", walk_forward=True)
        cfg = SimpleNamespace(env={"reward_mode": "dsr"})
        data = SimpleNamespace(
            **dict.fromkeys(
                (
                    "feat_cache",
                    "feature_cache_hash",
                    "feature_cache_mode",
                    "feature_cache_materialized",
                    "feature_columns",
                    "train_bars",
                    "train_sec",
                    "cache_dir",
                    "primary_sym",
                    "primary_ticks",
                    "schedule_path",
                    "env_vae",
                    "pre_ny_by_date",
                    "vae_model",
                    "primary_timeframe_bars",
                    "secondary_timeframe_bars",
                    "futures_identity",
                    "asset_class",
                )
            )
        )
        assets = SimpleNamespace(
            is_multi_seed=True,
            run_dir=self.root,
            train_bar_count=100,
            test_bar_count=20,
            seeds=[42, 43],
        )
        prep = SimpleNamespace(
            configuration=SimpleNamespace(cfg=cfg, args=args, device="cpu"),
            data=data,
            run_assets=assets,
        )
        for results, expected in (([{"seed": 42}, {"seed": 43}], [42, 43]), ([{"seed": 42}], None)):
            with (
                patch.object(sys, "argv", ["training"]),
                patch.object(training, "write_executed_code_record_from_environment"),
                patch.object(training, "_preflight_campaign_checkpoint"),
                patch.object(training, "prepare_training_run", return_value=prep),
                patch.object(training, "SeedRunContext"),
                patch.object(training, "run_seed_training", return_value=(results, 100)),
                patch.object(training, "finalize_training_run") as finalize,
                patch.object(training, "run_walk_forward_validation") as validate,
            ):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "every configured seed"):
                        training.main()
                    finalize.assert_not_called()
                    validate.assert_not_called()
                else:
                    training.main()
                    self.assertEqual(
                        [call.kwargs["seed"] for call in validate.call_args_list], expected
                    )
                    self.assertEqual(
                        [call.kwargs["run_dir"] for call in validate.call_args_list],
                        [self.root / "seeds/seed42", self.root / "seeds/seed43"],
                    )

    def test_registered_walk_forward_rejects_missing_purged_folds(self):
        from training.runner import walk_forward_validation as wf

        (self.root / "run_manifest.json").write_text('{"source": {}}')
        args = SimpleNamespace(
            registered_study_id="fixture",
            walk_forward=True,
            wf_splits=2,
            wf_steps=10,
            purge_bars=1,
            embargo_bars=1,
            label_horizon_bars=1,
        )
        with (
            patch.object(wf, "final_evaluation_deterministic", return_value=True),
            patch.object(wf, "source_state", return_value={}),
            patch.object(wf, "build_walk_forward_identity", return_value={}),
            patch.object(wf, "purged_walk_forward", return_value=iter([SimpleNamespace(fold=0)])),
            patch.object(wf, "load_walk_forward_progress") as progress,
            self.assertRaisesRegex(ValueError, "complete purged split set"),
        ):
            wf.run_walk_forward_validation(
                args=args,
                timesteps=10,
                train_bars=cast(Any, list(range(20))),
                train_sec=None,
                cfg=None,
                cache_dir=self.root,
                primary_sym="fixture",
                primary_ticks=None,
                schedule_path=self.root,
                feature_columns=[],
                run_dir=self.root,
                env_vae=None,
                pre_ny_by_date=None,
                device="cpu",
                vae_model=None,
                seed=42,
            )
        progress.assert_not_called()

    def test_registered_fold_resume_skips_seed_training(self):
        import sys

        from training.runner import training

        args = [
            "training",
            "--registered-study-id",
            "fixture",
            "--verified-input-manifest",
            "input.json",
            "--verified-input-sha256",
            "a" * 64,
            "--walk-forward",
            "--wf-splits",
            "2",
            "--studio-resume-fold",
            "1",
            "--resume-checkpoint",
            "checkpoint.zip",
            "--resume-checkpoint-sha256",
            "b" * 64,
            "--resume-receipt-sha256",
            "c" * 64,
        ]
        parsed = build_train_parser().parse_args(args[1:])
        cfg = OmegaConf.create({"ppo": {"total_timesteps": 20}, "env": {"reward_mode": "dsr"}})
        data = SimpleNamespace(
            **dict.fromkeys(
                (
                    "train_bars",
                    "train_sec",
                    "cache_dir",
                    "primary_sym",
                    "primary_ticks",
                    "schedule_path",
                    "feature_columns",
                    "env_vae",
                    "pre_ny_by_date",
                    "vae_model",
                    "primary_timeframe_bars",
                    "secondary_timeframe_bars",
                    "futures_identity",
                    "asset_class",
                )
            )
        )
        prep = SimpleNamespace(
            configuration=SimpleNamespace(args=parsed, cfg=cfg, device="cpu"),
            data=data,
            run_assets=SimpleNamespace(run_dir=self.root),
        )
        with (
            patch.object(sys, "argv", args),
            patch.object(training, "write_executed_code_record_from_environment"),
            patch.object(training, "prepare_training_run", return_value=prep),
            patch.object(training, "prepare_registered_fold_resume") as prepare,
            patch.object(training, "run_walk_forward_validation") as validate,
            patch.object(training, "run_seed_training") as train,
        ):
            training.main()
        prepare.assert_called_once_with(args=parsed, cfg=cfg, destination=self.root)
        self.assertEqual(validate.call_args.kwargs["resume_checkpoint"], "checkpoint.zip")
        train.assert_not_called()

    def test_invalid_inputs_are_rejected(self):
        for change in (
            {"study_id": "check"},
            {"study_id": "missing"},
            {"seeds": [42, 42]},
            {"seeds": [-1]},
            {"seeds": [True]},
            {"seeds": [2**32]},
            {"folds": [1]},
            {"folds": [0, 0]},
            {"folds": [0], "fold_steps": 0},
            {"purge_bars": 10},
            {"config": "../outside.yaml"},
            {"algorithm": "other"},
        ):
            with self.subTest(change=change), self.assertRaises(InvariantViolationError):
                preview_training_plan(self.root, self.payload | change)

    def test_registered_training_action_matches_draft_and_resources(self):
        registry = self.root / "logs/studio/admissions.json"
        registry.parent.mkdir(parents=True)
        payload = self.payload | {"seeds": [42]}
        draft = preview_training_plan(self.root, payload)
        action = {
            "action": "train",
            "study_id": "fixture",
            "revision": "action-r1",
            "args": [
                "train",
                "--config",
                str(self.candidate),
                "--algo",
                "ppo",
                "--seed",
                "42",
                "--registered-study-id",
                "fixture",
            ],
            "config_file_sha256": file_sha256(self.candidate),
            "resolved_config_sha256": draft["config_sha256"],
            "resource_context": {
                "mode": "local",
                "host": "fixture",
                "minimum_cpus": 2,
                "minimum_memory_bytes": 1024,
                "minimum_gpu_free_bytes": 0,
            },
        }

        def write_registry() -> Any:
            registry.write_text(
                json.dumps({"schema_version": "studio-admissions-v1", "actions": [action]})
            )

        write_registry()
        matched = preview_training_plan(self.root, payload)["registration"]
        self.assertEqual(matched["status"], "matched_draft")
        self.assertEqual(matched["minimum_cpus"], 2)
        self.assertEqual(
            preview_training_plan(self.root, self.payload)["registration"]["status"], "unregistered"
        )
        action["args"].extend(["--walk-forward", "--wf-splits", "2"])
        folded = payload | {"folds": [0, 1]}
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "walk-forward contract"):
            preview_training_plan(self.root, folded)
        action["walk_forward_contract"] = {
            "n_splits": 2,
            "purge_bars": 60,
            "embargo_bars": 20,
            "label_horizon_bars": 0,
            "fold_steps": 100,
        }
        write_registry()
        self.assertEqual(
            preview_training_plan(self.root, folded)["registration"]["status"], "matched_draft"
        )
        del action["args"][-3:]
        del action["walk_forward_contract"]
        action["resolved_config_sha256"] = "0" * 64
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "configuration changed"):
            preview_training_plan(self.root, payload)
        action["resolved_config_sha256"] = draft["config_sha256"]
        action["resource_context"]["minimum_cpus"] = 0
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "resource contract"):
            preview_training_plan(self.root, payload)

    def test_registered_baseline_requires_identical_split_and_resources(self):
        baseline = self.root / "config/baseline.yaml"
        baseline.write_text(self.candidate.read_text())
        payload = self.payload | {"folds": [0]}
        split = {
            "n_splits": 1,
            "purge_bars": 60,
            "embargo_bars": 20,
            "label_horizon_bars": 0,
            "fold_steps": 100,
        }
        record = {
            "study_id": "fixture",
            "study_revision": "r1",
            "algorithm": "ppo",
            "candidate_resolved_config_sha256": preview_training_plan(self.root, self.payload)[
                "config_sha256"
            ],
            "baseline_resolved_config_sha256": preview_training_plan(self.root, self.payload)[
                "config_sha256"
            ],
            "candidate_config_sha256": file_sha256(self.candidate),
            "baseline_config_path": "config/baseline.yaml",
            "baseline_config_sha256": file_sha256(baseline),
            "seeds": [42, 43],
            "folds": [0],
            "split_contract": split,
        }
        registry = self.root / "logs/studio/admissions.json"
        registry.parent.mkdir(parents=True)

        def write_registry() -> Any:
            registry.write_text(
                json.dumps(
                    {"schema_version": "studio-admissions-v1", "training_baselines": [record]}
                )
            )

        write_registry()
        self.assertEqual(
            preview_training_plan(self.root, payload)["baseline"]["status"], "matched_draft"
        )
        with self.assertRaisesRegex(InvariantViolationError, "registration"):
            preview_training_plan(self.root, payload | {"purge_bars": 61})
        record["study_revision"] = "stale"
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "registration"):
            preview_training_plan(self.root, payload)
        record["study_revision"] = "r1"
        record["baseline_resolved_config_sha256"] = "0" * 64
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "resolved configuration"):
            preview_training_plan(self.root, payload)
        baseline.write_text(self.candidate.read_text().replace("n_envs: 2", "n_envs: 3"))
        record["baseline_config_sha256"] = file_sha256(baseline)
        write_registry()
        with self.assertRaisesRegex(InvariantViolationError, "env"):
            preview_training_plan(self.root, payload)


if __name__ == "__main__":
    unittest.main()
