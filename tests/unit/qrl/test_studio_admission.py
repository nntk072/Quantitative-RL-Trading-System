"""Registered Studio admission contracts using isolated local evidence."""

import hashlib
import json
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import yaml
from omegaconf import OmegaConf
from qrl.studio.admission import _digest, resolve_registered_action
from qrl.studio.jobs import command_identity
from qrl.studio.server import StudioState, serve_studio

from artifacts.invariants import InvariantViolationError
from configuration.hashing import config_sha256, resolved_config_mapping
from training.cli_arguments import build_train_parser
from training.configuration.cli import load_merged_config


class StudioAdmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config/base").mkdir(parents=True)
        (self.root / "logs").mkdir()
        (self.root / "config/base/default.yaml").write_text(
            "studio:\n  admission_registry_path: logs/admissions.json\n", encoding="utf-8"
        )
        self.config = self.root / "config/fit.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "ppo": {"total_timesteps": 20, "n_steps": 5, "checkpoint_freq": 10},
                    "env": {"n_envs": 1, "vector_backend": "serial"},
                    "costs": {"use_tick_execution": False},
                    "data": {
                        "symbols": ["US100.cash"],
                        "timeframes": ["M1"],
                        "session_schedule_file": "data/schedule.csv",
                        "datasets": {
                            name: {
                                "raw_dir": "data",
                                **({"start_date": "2025-01-01"} if name == "testing" else {}),
                                "m1_files": {"US100.cash": "bars.csv"},
                            }
                            for name in ("training", "validation", "testing")
                        },
                        "split": {
                            "train_start": "2024-01-01",
                            "train_end": "2024-12-31",
                            "test_start": "2026-01-01",
                            "test_end": "2026-10-16",
                        },
                    },
                    "evaluation": {
                        "period_role": "development_validation",
                        "development_start": "2025-01-01",
                        "development_end": "2025-12-31",
                    },
                }
            ),
            encoding="utf-8",
        )
        self.output = self.root / "outputs/new"
        self.args = [
            "train",
            "--config",
            str(self.config),
            "--algo",
            "ppo",
            "--out",
            str(self.output),
        ]
        self.request = {"action": "train", "study_id": "study", "revision": "r1"}
        self.data = self.root / "logs/data.json"
        (self.root / "data").mkdir()
        bars = self.root / "data/bars.csv"
        bars.write_text("time,open,high,low,close\n", encoding="utf-8")
        schedule = self.root / "data/schedule.csv"
        schedule.write_text("date,close\n", encoding="utf-8")
        self.data.write_text(
            json.dumps(
                {
                    "schema": "market-inputs-v1",
                    "files": {
                        "data/bars.csv": hashlib.sha256(bars.read_bytes()).hexdigest(),
                        "data/schedule.csv": hashlib.sha256(schedule.read_bytes()).hexdigest(),
                    },
                }
            ),
            encoding="utf-8",
        )
        self.input_args = [
            "--verified-input-manifest",
            str(self.data),
            "--verified-input-sha256",
            hashlib.sha256(self.data.read_bytes()).hexdigest(),
        ]
        self.args.extend(self.input_args + ["--registered-study-id", "study"])
        self.receipt = self.root / "logs/admission.json"
        self.registry = self.root / "logs/studio/admissions.json"
        self.registry.parent.mkdir()
        self.configure_registry()

    def configure_registry(
        self,
        *,
        extra: dict[str, Any] | None = None,
        resource_overrides: dict[str, Any] | None = None,
    ) -> None:
        def sha(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        action = self.request["action"]
        kind = "evaluate" if action == "evaluate" else "train"
        resources = {
            "mode": "local",
            "host": socket.gethostname(),
            "minimum_cpus": 1,
            "minimum_memory_bytes": 0,
            "minimum_gpu_free_bytes": 0,
        }
        resources.update(resource_overrides or {})
        cfg = (
            OmegaConf.load(self.config)
            if action == "evaluate"
            else load_merged_config(build_train_parser().parse_args(self.args[1:]))
        )
        config_hash = config_sha256(
            resolved_config_mapping(OmegaConf.to_container(cfg, resolve=True))
        )
        identity = {
            "action": action,
            "study_id": "study",
            "revision": "r1",
            "source_commit": "commit",
            "data_manifest_sha256": sha(self.data),
            "period_role": "development_validation",
            "draft_sha256": _digest(self.request),
            "config_sha256": config_hash,
            "resource_context_sha256": _digest(resources),
            "command_sha256": command_identity(kind, self.args, (self.output,)),
        }
        pins = {}
        if action == "evaluate":
            run = self.root / "outputs/source"
            pins = {
                "run_manifest_sha256": sha(run / "run_manifest.json"),
                "checkpoint_sha256": sha(run / "model.zip"),
            }
            identity.update(pins)
        elif action == "resume":
            pins = dict(self.resume_pins)
            identity.update(pins)
        keys = ["study", "data", "period", "risk", "resources", "source", "output"]
        if action in {"evaluate", "resume"}:
            keys.append("checkpoint")
        gates = {key: "PASS" for key in keys}
        self.receipt.write_text(
            json.dumps(
                {
                    "schema_version": "run-admission-v1",
                    "status": "ADMITTED",
                    "identity": identity,
                    "gates": gates,
                    "evidence": {
                        key: {"path": "logs/data.json", "sha256": sha(self.data)} for key in gates
                    },
                }
            ),
            encoding="utf-8",
        )
        self.record = {
            "action": action,
            "study_id": "study",
            "revision": "r1",
            "source_commit": "commit",
            "data_manifest_path": "logs/data.json",
            "data_manifest_sha256": sha(self.data),
            "config_path": str(self.config.relative_to(self.root)),
            "config_file_sha256": sha(self.config),
            "resolved_config_sha256": config_hash,
            "args": self.args,
            "output": str(self.output),
            "resource_context": resources,
            "receipt_path": "logs/admission.json",
            "receipt_sha256": sha(self.receipt),
        }
        self.record.update(pins)
        self.record.update(extra or {})
        self.registry.write_text(
            json.dumps({"schema_version": "studio-admissions-v1", "actions": [self.record]})
        )

    def assert_cli_dispatch(self, job) -> None:
        """Exercise the real CLI dispatcher with a recorder in place of compute."""
        from qrl.studio.jobs import _build_allowlisted_command

        module_name = (
            "training.runner.training"
            if job.kind == "train"
            else "evaluation.reanalysis.checkpoint_reanalysis"
        )
        runner = ModuleType(module_name)
        observed = []
        runner.__dict__["main"] = Mock(side_effect=lambda: observed.append(sys.argv[1:]))
        command = _build_allowlisted_command(job.kind, job.args)
        self.assertEqual(
            command[1:3], ["-m", "training.cli" if job.kind == "train" else "evaluation.cli"]
        )
        if job.kind == "train":
            from training.cli import main
        else:
            from evaluation.cli import main
        with (
            patch.dict(sys.modules, {module_name: runner}),
            patch.object(sys, "argv", command[2:]),
            patch(
                "compute.slurm.inventory.read_inventory",
                return_value=SimpleNamespace(granted_cpus=1),
            ),
            patch("compute.slurm.thread_limits.apply_process_torch_threads"),
        ):
            main()
        runner.main.assert_called_once_with()
        self.assertEqual(observed, [list(job.args[1:])])
        if job.kind == "train":
            parsed = build_train_parser().parse_args(observed[0])
            self.assertEqual(
                config_sha256(
                    resolved_config_mapping(
                        OmegaConf.to_container(load_merged_config(parsed), resolve=True)
                    )
                ),
                job.identity["config_sha256"],
            )

    def test_registered_training_dispatch_reaches_runner_with_resolved_config(self) -> None:
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assert_cli_dispatch(job)

    def test_registered_walk_forward_requires_matching_split_contract(self) -> None:
        self.args.extend(
            [
                "--walk-forward",
                "--wf-splits",
                "2",
                "--purge-bars",
                "3",
                "--embargo-bars",
                "2",
                "--label-horizon-bars",
                "1",
                "--wf-steps",
                "15",
            ]
        )
        contract = {
            "n_splits": 2,
            "purge_bars": 3,
            "embargo_bars": 2,
            "label_horizon_bars": 1,
            "fold_steps": 15,
        }
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            self.configure_registry()
            with self.assertRaisesRegex(InvariantViolationError, "walk-forward contract"):
                resolve_registered_action(self.root, self.request)
            self.configure_registry(extra={"walk_forward_contract": contract})
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assert_cli_dispatch(job)
            self.configure_registry(extra={"walk_forward_contract": {**contract, "purge_bars": 0}})
            with self.assertRaisesRegex(InvariantViolationError, "walk-forward contract"):
                resolve_registered_action(self.root, self.request)

    def test_registered_sac_admission_reaches_dispatch_without_training(self) -> None:
        self.args[self.args.index("ppo")] = "sac"
        config = yaml.safe_load(self.config.read_text())
        config["sac"] = {"train_freq": 1, "gradient_steps": 1}
        self.config.write_text(yaml.safe_dump(config))
        self.configure_registry()
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assert_cli_dispatch(job)

    def test_registered_gpu_sampling_follows_resolved_config(self) -> None:
        config = yaml.safe_load(self.config.read_text())
        config["resources"] = {"enabled": True, "sample_interval_seconds": 12}
        self.config.write_text(yaml.safe_dump(config))
        self.configure_registry(resource_overrides={"minimum_gpu_free_bytes": 100})
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
            patch(
                "compute.slurm.worker_resources.gpu_memory_inventory",
                return_value=[{"free_bytes": 100}],
            ),
            patch(
                "compute.slurm.resources.gpu_sample", side_effect=AssertionError("hardware query")
            ),
        ):
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assertEqual(job.gpu_sample_interval_seconds, 12)
            config["resources"]["enabled"] = False
            self.config.write_text(yaml.safe_dump(config))
            self.configure_registry()
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assertIsNone(job.gpu_sample_interval_seconds)

    def test_registered_http_preview_submit_and_retry(self) -> None:
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
            patch("qrl.studio.jobs.Thread") as worker,
        ):
            server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(route: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}{route}",
                    json.dumps(payload).encode(),
                    {"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as error:
                    return error.code, json.load(error)

            try:
                status, preview = post("/api/actions/preview", self.request)
                self.assertEqual(status, 200, preview)
                summary = preview["execution_summary"]
                self.assertEqual(summary["resources"]["minimum_cpus"], 1)
                self.assertEqual(summary["resources"]["mode"], "local")
                self.assertEqual(summary["steps_per_seed"], 20)
                self.assertEqual(summary["seeds"], [42])
                self.assertEqual(summary["outputs"], ["outputs/new"])
                self.assertIsNone(summary["cost_usd"])
                self.assertIsNone(summary["duration_seconds"])
                worker.return_value.start.assert_not_called()
                submit = self.request | {"preview_id": preview["preview_id"], "request_id": "one"}
                status, first = post("/api/train/launch", submit)
                self.assertEqual(status, 202, first)
                status, second = post("/api/actions/submit", submit)
                self.assertEqual(status, 202, second)
                self.assertEqual(first["job_id"], second["job_id"])
                direct = {
                    "kind": "train",
                    "study_id": self.request["study_id"],
                    "revision": self.request["revision"],
                    "preview_id": preview["preview_id"],
                    "request_id": "one",
                }
                status, third = post("/api/jobs", direct)
                self.assertEqual(status, 202, third)
                self.assertEqual(first["job_id"], third["job_id"])
                status, _ = post("/api/jobs", direct | {"args": ["unexpected"]})
                self.assertEqual(status, 400)
                self.data.write_text("changed")
                status, _ = post("/api/actions/submit", submit)
                self.assertEqual(status, 400)
                worker.return_value.start.assert_called_once()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_unknown_revision_and_changed_source_are_rejected(self) -> None:
        with (
            patch("qrl.studio.admission._source_commit", return_value="different"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
        ):
            with self.assertRaises(InvariantViolationError):
                resolve_registered_action(self.root, self.request)
            with self.assertRaises(InvariantViolationError):
                resolve_registered_action(self.root, self.request | {"revision": "unknown"})
            with self.assertRaises(InvariantViolationError):
                resolve_registered_action(self.root, self.request | {"args": ["train"]})

    def test_resource_context_requires_current_host_and_allocation(self) -> None:
        from qrl.studio.admission import _validate_resources

        context = {
            "mode": "local",
            "host": socket.gethostname(),
            "minimum_cpus": 1,
            "minimum_memory_bytes": 0,
            "minimum_gpu_free_bytes": 0,
        }
        _validate_resources(self.root, context)
        with self.assertRaises(InvariantViolationError):
            _validate_resources(self.root, context | {"host": "other-host"})
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(InvariantViolationError):
            _validate_resources(self.root, context | {"mode": "slurm", "job_id": "123"})
        with (
            patch("compute.slurm.worker_resources.gpu_memory_inventory", return_value=[]),
            self.assertRaises(InvariantViolationError),
        ):
            _validate_resources(self.root, context | {"minimum_gpu_free_bytes": 1})

    def make_source_run(self) -> Path:
        from artifacts.typed_manifests import RUN_DOCUMENT_FIELDS

        run = self.root / "outputs/source"
        run.mkdir(parents=True)
        cfg = load_merged_config(build_train_parser().parse_args(self.args[1:]))
        OmegaConf.save(cfg, run / "config.yaml", resolve=True)
        checkpoint = run / "model.zip"
        from zipfile import ZipFile

        with ZipFile(checkpoint, "w") as archive:
            archive.writestr("model", "fixture")
        doc: dict[str, Any] = {
            key: 0 if kind is int else "" if kind is str else {} if kind is dict else None
            for key, kind in RUN_DOCUMENT_FIELDS.items()
        }
        doc.update(
            manifest_version=7, seed=42, completed_steps=10, feature_fit_scope="train_mask_only"
        )
        doc["config"] = {
            "path": str(run / "config.yaml"),
            "sha256": hashlib.sha256((run / "config.yaml").read_bytes()).hexdigest(),
        }
        doc["source"] = {"available": True, "head": "commit", "dirty_files": []}
        doc["training_protocol"] = {
            "study_id": "study",
            "verified_input_manifest_sha256": hashlib.sha256(self.data.read_bytes()).hexdigest(),
        }
        doc["datasets"] = {
            name: {"sha256": "a" * 64}
            for name in ("train_bars", "train_features", "test_bars", "test_features")
        }
        doc["checkpoint"] = {
            "path": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "kind": "full_resume",
        }
        doc["split"] = {
            "train_start": "2024-01-01",
            "train_end": "2024-12-31",
            "evaluation_start": "2025-01-01",
            "evaluation_end": "2025-12-31",
            "test_start": "2026-01-01",
            "test_end": "2026-10-16",
        }
        doc["metrics_protocol"] = {
            "evaluation_period_role": "development_validation",
            "evaluation_scope": "development_validation",
            "report_only_test_evaluation": "not_applicable",
            "development_validation_evaluation": "completed",
            "source_context": {
                "validation_decision_start": "2025-01-01",
                "development_validation_end": "2025-12-31",
                "loaded_data_end_inclusive": "2025-12-31",
            },
        }
        (run / "run_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        return run

    def assert_http_dispatch(self, route: str) -> None:
        server = serve_studio(StudioState(repo_root=self.root), host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}{path}",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, json.load(error)

        try:
            with patch("qrl.studio.jobs.Thread") as worker:
                status, preview = post("/api/actions/preview", self.request)
                self.assertEqual(status, 200, preview)
                request = self.request | {
                    "preview_id": preview["preview_id"],
                    "request_id": self.request["action"],
                }
                status, first = post(route, request)
                self.assertEqual(status, 202, first)
                status, second = post(route, request)
                self.assertEqual(status, 202, second)
                self.assertEqual(first["job_id"], second["job_id"])
                direct = {
                    "kind": self.request["action"],
                    "study_id": self.request["study_id"],
                    "revision": self.request["revision"],
                    "preview_id": preview["preview_id"],
                    "request_id": self.request["action"],
                }
                status, third = post("/api/jobs", direct)
                self.assertEqual(status, 202, third)
                self.assertEqual(first["job_id"], third["job_id"])
                worker.return_value.start.assert_called_once()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_evaluation_and_resume_require_verified_checkpoint(self) -> None:
        run = self.make_source_run()
        checkpoint = run / "model.zip"
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            self.request["action"] = "evaluate"
            self.config = run / "config.yaml"
            self.args = [
                "reanalyze",
                "--run",
                str(run),
                "--output",
                str(self.output),
                "--development-validation",
                *self.input_args,
                "--checkpoint",
                str(checkpoint),
            ]
            self.configure_registry()
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assertEqual(job.kind, "evaluate")
            self.assert_cli_dispatch(job)
            self.assert_http_dispatch("/api/train/evaluate")
            checkpoint.write_bytes(b"changed")
            with self.assertRaises((ValueError, InvariantViolationError)):
                resolve_registered_action(self.root, self.request)
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises((ValueError, InvariantViolationError)):
                resolve_registered_action(self.root, self.request)

    def test_report_period_and_stage_are_rejected(self) -> None:
        from qrl.studio.admission import _development_window

        from evaluation.period_role import validate_development_reanalysis

        cfg = load_merged_config(build_train_parser().parse_args(self.args[1:]))
        cfg.evaluation.development_start = "2026-02-01"
        cfg.evaluation.development_end = "2026-03-31"
        cfg.data.split.test_start = "2026-04-01"
        cfg.data.datasets.testing.start_date = "2026-02-01"
        with self.assertRaises((ValueError, InvariantViolationError)):
            _development_window(cfg)
        cfg.evaluation.development_start = "2025-01-01"
        cfg.evaluation.development_end = "2025-12-31"
        cfg.data.split.test_start = "2026-01-01"
        cfg.data.datasets.testing.start_date = "2025-01-01"
        cfg.evaluation.stages = [
            {
                "name": "dev",
                "role": "development_validation",
                "start": "2025-01-01",
                "end": "2025-12-31",
            },
            {
                "name": "report",
                "role": "final_report_only",
                "start": "2026-01-01",
                "end": "2026-10-16",
            },
        ]
        with self.assertRaises(ValueError):
            validate_development_reanalysis(cfg)

    def test_interrupted_resume_uses_real_checkpoint_callback_and_new_owner(self) -> None:
        self.assert_interrupted_resume_contract()

    def test_interrupted_sac_resume_uses_collection_boundary(self) -> None:
        self.args[self.args.index("ppo")] = "sac"
        self.assert_interrupted_resume_contract()

    def test_registered_fold_resume_preserves_source_and_checks_identity(self) -> None:
        from zipfile import ZipFile

        from learning.rl.callbacks import PeriodicCheckpointCallback
        from training.artifacts.walk_forward import (
            _write_walk_forward_fold_receipt,
            build_walk_forward_identity,
            fold_identity_sha256,
            fold_split_sha256,
        )
        from training.configuration.studio_checkpoint import (
            registered_fit_lease,
            registered_fold_checkpoint_identity,
        )
        from training.runner.walk_forward_validation import prepare_registered_fold_resume

        self.args.extend(
            [
                "--walk-forward",
                "--wf-splits",
                "2",
                "--purge-bars",
                "3",
                "--embargo-bars",
                "2",
                "--label-horizon-bars",
                "1",
                "--wf-steps",
                "15",
            ]
        )
        run = self.make_source_run()
        parsed = build_train_parser().parse_args(self.args[1:])
        cfg = load_merged_config(parsed)
        protocol = build_walk_forward_identity(
            run_manifest_path=run / "run_manifest.json",
            seed=42,
            wf_splits=2,
            purge_bars=3,
            embargo_bars=2,
            label_horizon_bars=1,
            wf_steps=15,
        )
        split0 = fold_split_sha256([0], [1])
        split1 = fold_split_sha256([0, 1], [2, 3])
        record = {
            "fold": 0,
            "split_sha256": split0,
            "fold_identity_sha256": fold_identity_sha256(protocol, 0, split0),
        }
        _write_walk_forward_fold_receipt(
            run / "walk_forward_folds", identity=protocol, record=record
        )
        identity = registered_fold_checkpoint_identity(
            root=self.root,
            run=run,
            cfg=cfg,
            args=parsed,
            seed=42,
            source_commit="commit",
            fold=1,
            split_sha256=split1,
        )
        folder = run / "walk_forward_checkpoints/fold_1"
        callback = PeriodicCheckpointCallback(
            save_freq=10, save_path=folder, checkpoint_identity=identity
        )

        def save(path, **_kwargs):
            with ZipFile(f"{path}.zip", "w") as archive:
                archive.writestr("model", "fixture")

        fixture_model = SimpleNamespace(
            save=save, num_timesteps=10, n_steps=5, n_envs=1, _checkpoint_callback_root=[callback]
        )
        callback.model = cast(Any, fixture_model)
        callback.num_timesteps = 10
        with (
            registered_fit_lease(folder),
            patch("learning.rl.callbacks.serialize_training_runtime", return_value=b"runtime"),
        ):
            callback._save()
        checkpoint = folder / "ppo_ckpt_10_steps.zip"
        receipt = Path(f"{checkpoint}.json")

        def sha(path: Any) -> Any:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        self.resume_pins = {
            "checkpoint_identity": identity,
            "checkpoint_sha256": sha(checkpoint),
            "checkpoint_receipt_sha256": sha(receipt),
        }
        self.request["action"] = "resume"
        self.args.extend(
            [
                "--studio-resume-fold",
                "1",
                "--resume-checkpoint",
                str(checkpoint),
                "--resume-checkpoint-sha256",
                sha(checkpoint),
                "--resume-receipt-sha256",
                sha(receipt),
            ]
        )
        contract = {
            "n_splits": 2,
            "purge_bars": 3,
            "embargo_bars": 2,
            "label_horizon_bars": 1,
            "fold_steps": 15,
        }
        self.configure_registry(
            extra={
                "checkpoint_run": str(run),
                "maximum_timesteps": 15,
                "walk_forward_contract": contract,
                "fold_split_sha256": split1,
            }
        )
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assert_cli_dispatch(job)
            with registered_fit_lease(folder), self.assertRaisesRegex(ValueError, "still active"):
                resolve_registered_action(self.root, self.request)
            with (
                patch(
                    "training.setup.model_state._validate_q5_resume_state",
                    side_effect=ValueError("full-split environment state"),
                ),
                self.assertRaisesRegex(ValueError, "full-split environment state"),
            ):
                resolve_registered_action(self.root, self.request)
        destination = self.root / "outputs/continuation"
        destination.mkdir()
        (destination / "config.yaml").write_bytes((run / "config.yaml").read_bytes())
        before = {p: p.read_bytes() for p in (checkpoint, receipt, run / "run_manifest.json")}
        args = build_train_parser().parse_args(self.args[1:])
        with (
            patch(
                "training.runner.walk_forward_validation.repository_root", return_value=self.root
            ),
            patch(
                "training.runner.walk_forward_validation.source_state",
                return_value={"available": True, "head": "commit", "dirty_files": []},
            ),
        ):
            prepare_registered_fold_resume(args=args, cfg=cfg, destination=destination)
        self.assertTrue((destination / "walk_forward_folds/fold_0.json").is_file())
        self.assertEqual(
            json.loads((destination / "walk_forward.json").read_text())["status"], "incomplete"
        )
        from contextlib import ExitStack

        import numpy as np
        import pandas as pd

        import training.runner.walk_forward_validation as wf

        args.arch = "tcn"
        model = SimpleNamespace(num_timesteps=10, stop_candidate_schema={}, learn=Mock())
        env = SimpleNamespace(
            observation_schema={},
            trade_setup_observation_schema={},
            candidate_geometry_observation_schema={},
        )
        bars = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
        features = pd.DataFrame({"feature": [1.0, 2.0]})
        splits = [
            SimpleNamespace(fold=0, train_idx=np.array([0]), test_idx=np.array([1])),
            SimpleNamespace(fold=1, train_idx=np.array([0, 1]), test_idx=np.array([2, 3])),
        ]
        metrics = SimpleNamespace(max_drawdown=0.0, total_return_pct=0.0, n_trades=0)
        args_to_patch = {
            "repository_root": self.root,
            "source_state": {"available": True, "head": "commit", "dirty_files": []},
            "final_evaluation_deterministic": True,
            "purged_walk_forward": splits,
            "build_walkforward_fold_features": (features, features, self.root / "cache"),
            "attach_policy_market_context": features,
            "publish_observation_memmap": self.root / "obs.npy",
            "make_env": env,
            "load_sb3_training_checkpoint": model,
            "build_stop_candidate_schema": {},
            "build_eval_provider": object(),
            "ticks_covering": None,
            "build_eval_common": ({}, None, None, None, False),
            "_evaluate_final_split": {
                "equity": [1.0, 2.0],
                "trades": [],
                "completed_data_split": True,
            },
            "calculate_metrics": metrics,
            "evaluation_periods_per_year": 252.0,
            "account_path_metric_inputs": {},
            "performance_metrics_payload": {
                "sharpe": None,
                "metric_availability": {"sharpe": "unavailable"},
                "metric_denominators": {"sharpe": None},
                "metric_sample_counts": {"sharpe": 0},
            },
        }
        with ExitStack() as stack:
            for name, value in args_to_patch.items():
                stack.enter_context(patch.object(wf, name, return_value=value))
            stack.enter_context(patch.object(wf, "_setup_rngs"))
            for name in (
                "build_vector_env",
                "validate_model_architecture",
                "validate_model_observation_schema",
                "validate_model_trade_setup_observation_schema",
                "validate_model_candidate_geometry_observation_schema",
            ):
                stack.enter_context(patch(f"learning.rl.agent.{name}", return_value=object()))
            wf.run_walk_forward_validation(
                args=args,
                timesteps=20,
                train_bars=bars,
                train_sec=None,
                cfg=cfg,
                cache_dir=self.root,
                primary_sym="fixture",
                primary_ticks=None,
                schedule_path=self.root,
                feature_columns=["feature"],
                run_dir=destination,
                env_vae=None,
                pre_ny_by_date=None,
                device="cpu",
                vae_model=None,
                seed=42,
                resume_checkpoint=checkpoint,
            )
        model.learn.assert_called_once()
        self.assertEqual(model.learn.call_args.kwargs["total_timesteps"], 5)
        self.assertFalse(model.learn.call_args.kwargs["reset_num_timesteps"])
        self.assertEqual(
            json.loads((destination / "walk_forward.json").read_text())["status"], "complete"
        )
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def assert_interrupted_resume_contract(self) -> None:
        from types import SimpleNamespace
        from zipfile import ZipFile

        from artifacts.checkpoint_resume import checkpoint_receipt_path
        from learning.rl.callbacks import PeriodicCheckpointCallback
        from training.artifacts import write_run_config_snapshot
        from training.configuration.studio_checkpoint import (
            registered_checkpoint_identity,
            registered_fit_lease,
        )

        run = self.root / "outputs/interrupted"
        parsed = build_train_parser().parse_args(self.args[1:])
        cfg = load_merged_config(parsed)
        write_run_config_snapshot(run, cfg)
        identity = registered_checkpoint_identity(
            root=self.root, run=run, cfg=cfg, args=parsed, seed=42, source_commit="commit"
        )
        model_dir = run / "model"
        model_dir.mkdir()
        callback = PeriodicCheckpointCallback(
            save_freq=10, save_path=model_dir, checkpoint_identity=identity
        )

        def save(path, **_kwargs):
            with ZipFile(f"{path}.zip", "w") as archive:
                archive.writestr("model", "fixture")

        fixture_model = SimpleNamespace(
            save=save, num_timesteps=10, n_steps=5, n_envs=1, _checkpoint_callback_root=[callback]
        )
        callback.model = cast(Any, fixture_model)
        if parsed.algo == "sac":
            del fixture_model.n_steps
            fixture_model.train_freq = SimpleNamespace(
                frequency=1, unit=SimpleNamespace(value="step")
            )
        callback.num_timesteps = 10
        callback._save_pending = True
        with (
            registered_fit_lease(run),
            patch("learning.rl.callbacks.serialize_training_runtime", return_value=b"runtime"),
        ):
            callback._on_rollout_start()
        checkpoint = model_dir / "ppo_ckpt_10_steps.zip"
        receipt = checkpoint_receipt_path(checkpoint)

        def sha(path: Any) -> Any:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        self.resume_pins = {
            "checkpoint_identity": identity,
            "checkpoint_sha256": sha(checkpoint),
            "checkpoint_receipt_sha256": sha(receipt),
        }
        original = {p: p.read_bytes() for p in (checkpoint, receipt, Path(f"{checkpoint}.runtime"))}
        self.request["action"] = "resume"
        self.args = self.args + [
            "--resume-checkpoint",
            str(checkpoint),
            "--resume-checkpoint-sha256",
            sha(checkpoint),
            "--resume-receipt-sha256",
            sha(receipt),
        ]
        self.configure_registry(extra={"checkpoint_run": str(run), "maximum_timesteps": 20})
        with (
            patch("qrl.studio.admission._source_commit", return_value="commit"),
            patch(
                "qrl.studio.governance._load_study_catalog_cached",
                return_value={"studies": [{"id": "study", "type": "empirical"}]},
            ),
            patch("training.configuration.survival_gate.validate_portfolio_gate"),
        ):
            job, _, _ = resolve_registered_action(self.root, self.request)
            self.assertEqual(job.identity["checkpoint_identity"], identity)
            self.assert_cli_dispatch(job)
            self.assert_http_dispatch("/api/train/resume")
            checkpoint.write_bytes(b"changed")
            with self.assertRaises((ValueError, InvariantViolationError)):
                resolve_registered_action(self.root, self.request)
            checkpoint.write_bytes(original[checkpoint])
            receipt.write_text("{}")
            with self.assertRaises((ValueError, InvariantViolationError)):
                resolve_registered_action(self.root, self.request)
            receipt.write_bytes(original[receipt])
            (run / "early_abort.json").write_text("{}")
            with self.assertRaises((ValueError, InvariantViolationError)):
                resolve_registered_action(self.root, self.request)
            (run / "early_abort.json").unlink()
        for path, content in original.items():
            self.assertEqual(path.read_bytes(), content)
