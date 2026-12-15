"""Regression checks for experiment run artifact admission."""

import argparse
import hashlib
import importlib.util
import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from experiments.runs import baseline_cache_rebuild, checkpoints, runtime_metadata, state_store

MODULE_PATH = Path(__file__).resolve().parents[3] / "experiments/runs/execution.py"
SPEC = importlib.util.spec_from_file_location("experiment_run_controller", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
controller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller)


def test_worker_command_binds_one_gpu_from_shared_allocation() -> None:
    from compute.slurm.worker_dispatch import _parse_srun

    command = controller.worker_command(
        [sys.executable, "-m", "experiments.runs.variant_worker"],
        node="gpuarm2",
        gpu_type="gh200",
        cpus=7,
        gpu_count=1,
        gpu_id=1,
        available_gpu_count=2,
        cpu_mask="0x7f",
        expected_cpu_ids=list(range(7)),
        step_cpus=48,
    )

    assert command[:9] == [
        "srun",
        "--overlap",
        "--nodes=1",
        "--ntasks=1",
        "--nodelist=gpuarm2",
        "--cpus-per-task=48",
        "--gpus=gh200:1",
        "--gpu-bind=map_gpu:1",
        "--cpu-bind=mask_cpu:0x7f",
    ]
    assert command[9:11] == ["--chdir", str(controller.ROOT)]
    parsed = _parse_srun(command[1:])
    assert parsed["gpu_count"] == 1
    assert parsed["gpu_id"] == 1


def test_worker_command_uses_explicit_cpu_mask_when_provided() -> None:
    command = controller.worker_command(
        ["python", "train.py"],
        node="gpuarm1",
        gpu_type="gh200",
        cpus=5,
        cpu_mask="0x3e0",
        expected_cpu_ids=list(range(5, 10)),
        step_cpus=48,
    )

    assert "--cpu-bind=mask_cpu:0x3e0" in command
    assert "--exact" not in command
    assert "--expected-cpus" in command
    assert ",".join(str(cpu) for cpu in range(5, 10)) in command
    guard_path = Path(command[command.index("--expected-cpus") - 1])
    assert guard_path == (controller.ROOT / "scripts/compute/slurm/verify_worker_cpu_affinity.py")
    assert guard_path.is_file()
    assert command[-2:] == ["python", "train.py"]


def test_experiment_run_entrypoints_follow_current_layout() -> None:
    from experiments.runs import execution

    assert controller.experiment_run_data_inputs is execution.experiment_run_data_inputs
    assert controller.main is not execution.main
    assert controller.VARIANT_WORKER_MODULE == "experiments.runs.variant_worker"
    assert (controller.ROOT / "experiments/runs/variant_worker.py").is_file()
    assert controller.RESOURCE_SAMPLER_SCRIPT == (controller.ROOT / "compute/slurm/resources.py")
    assert controller.RESOURCE_SAMPLER_SCRIPT.is_file()


def test_worker_step_envelope_must_cover_the_cpu_mask() -> None:
    with pytest.raises(ValueError, match="cannot be smaller"):
        controller.worker_command(
            ["python", "train.py"],
            node="gpuarm1",
            gpu_type="gh200",
            cpus=5,
            step_cpus=4,
        )


def test_worker_cpu_masks_are_disjoint_and_reject_oversubscription() -> None:
    cpu_ids = list(range(48))
    masks = [controller.cpu_mask_for_slot(cpu_ids, slot, 5) for slot in range(9)]

    assert all(len(ids) == 5 for _, ids in masks)
    assert len({cpu for _, ids in masks for cpu in ids}) == 45
    assert masks[0][0] == "0x1f"
    assert masks[1][0] == "0x3e0"
    assert controller.cpu_mask_for_slot(cpu_ids, 45, 1)[1] == [45]
    with pytest.raises(ValueError, match="only 3 remain"):
        controller.cpu_mask_for_slot(cpu_ids, 9, 5)


def test_worker_slot_distribution_uses_capacities_without_overbooking() -> None:
    assert controller.distribute_worker_slots(
        5,
        {"gpuarm2": 2, "gpuarm1": 3},
    ) == {"gpuarm1": 3, "gpuarm2": 2}


def test_worker_slot_distribution_rejects_request_above_total_capacity() -> None:
    with pytest.raises(ValueError, match="exceeds the resource-derived capacity"):
        controller.distribute_worker_slots(4, {"gpuarm1": 1, "gpuarm2": 2})


def test_worker_slot_distribution_is_deterministic_for_ties_and_zero_request() -> None:
    assert controller.distribute_worker_slots(0, {"z-node": 0, "a-node": 0}) == {
        "a-node": 0,
        "z-node": 0,
    }
    assert controller.distribute_worker_slots(3, {"z-node": 2, "a-node": 2}) == {
        "a-node": 2,
        "z-node": 1,
    }


def test_worker_shutdown_signal_sets_the_stop_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller, "STOP", False)

    controller.signal_stop(15, None)

    assert controller.STOP is True


def test_worker_node_cpu_metadata_uses_node_local_cpu_ids(tmp_path: Path) -> None:
    queue_root = tmp_path / "worker_queue"
    ready = queue_root / "job-123" / "gpuarm2" / "ready"
    ready.parent.mkdir(parents=True)
    ready.write_text(
        json.dumps({"node": "gpuarm2", "job_id": "job-123", "cpu_ids": list(range(48))})
    )

    cpu_ids = controller.worker_node_cpu_ids(queue_root, "job-123", "gpuarm2.int.triton.aalto.fi")

    assert cpu_ids == list(range(48))
    assert controller.cpu_mask_for_slot(cpu_ids, 0, 47)[1] == list(range(47))
    assert controller.cpu_mask_for_slot(cpu_ids, 47, 1)[1] == [47]


def test_worker_node_cpu_metadata_rejects_allocation_identity_mismatch(tmp_path: Path) -> None:
    queue_root = tmp_path / "worker_queue"
    ready = queue_root / "job-123" / "gpuarm2" / "ready"
    ready.parent.mkdir(parents=True)
    ready.write_text(
        json.dumps({"node": "gpuarm1", "job_id": "job-123", "cpu_ids": list(range(48))})
    )

    with pytest.raises(RuntimeError, match="identity mismatch"):
        controller.worker_node_cpu_ids(queue_root, "job-123", "gpuarm2")


def test_resource_sampler_does_not_reserve_a_gpu() -> None:
    command = controller.worker_command(
        ["python", "sample.py"],
        node="gpuarm1",
        gpu_type="gh200",
        cpus=1,
        gpu_count=0,
    )
    assert not any(argument.startswith("--gpus=") for argument in command)
    assert not any(argument.startswith("--gpu-bind=") for argument in command)


def testaction_space_width_validation_supports_legacy_discrete_and_box() -> None:
    assert controller.action_space_matches_width(SimpleNamespace(shape=(), n=20), 20)
    assert controller.action_space_matches_width(SimpleNamespace(shape=(), n=np.int64(20)), 20)
    assert controller.action_space_matches_width(SimpleNamespace(shape=(5,)), 5)
    assert not controller.action_space_matches_width(SimpleNamespace(shape=(), n=19), 20)
    assert not controller.action_space_matches_width(SimpleNamespace(shape=(4,)), 5)


def test_experiment_run_source_snapshot_archives_and_verifies_exact_hashed_files(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repo"
    source_dir = repository / "quant_rl"
    source_dir.mkdir(parents=True)
    source = source_dir / "trainer.py"
    source.write_text("value = 1\n", encoding="utf-8")
    sources = [source]
    expected_hashes = {"quant_rl/trainer.py": controller.sha256_file(source)}
    archive_path = tmp_path / "experiment_run" / "source_snapshot.zip"

    record = controller.write_experiment_run_source_snapshot(
        repository,
        sources,
        archive_path,
        git_sha="a" * 40,
        expected_source_hashes=expected_hashes,
    )

    with zipfile.ZipFile(archive_path) as archive:
        assert archive.read("quant_rl/trainer.py") == b"value = 1\n"
        snapshot_manifest = json.loads(archive.read("source_manifest.json"))
    assert snapshot_manifest == {
        "schema_version": 1,
        "git_sha": "a" * 40,
        "files": expected_hashes,
    }
    assert record["file_count"] == 1
    assert controller.verify_experiment_run_source_snapshot(archive_path, record) == (
        True,
        "verified",
    )

    duplicate_path = tmp_path / "experiment-run-copy" / "source_snapshot.zip"
    duplicate_record = controller.write_experiment_run_source_snapshot(
        repository,
        sources,
        duplicate_path,
        git_sha="a" * 40,
        expected_source_hashes=expected_hashes,
    )
    assert duplicate_record["sha256"] == record["sha256"]

    source.write_text("value = 2\n", encoding="utf-8")
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.read("quant_rl/trainer.py") == b"value = 1\n"

    archive_bytes = archive_path.read_bytes()
    archive_path.write_bytes(archive_bytes[:-1] + bytes([archive_bytes[-1] ^ 1]))
    valid, reason = controller.verify_experiment_run_source_snapshot(archive_path, record)
    assert not valid
    assert reason == "source snapshot archive hash mismatch"


def test_experiment_run_source_snapshot_fails_if_source_changes_during_snapshot(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    source = repository / "trainer.py"
    source.write_text("value = 1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="changed while creating"):
        controller.write_experiment_run_source_snapshot(
            repository,
            [source],
            tmp_path / "experiment_run" / "source_snapshot.zip",
            git_sha="a" * 40,
            expected_source_hashes={"trainer.py": "b" * 64},
        )


@pytest.mark.parametrize(
    "steps,checkpoint,train_ok,gate_reason,expected,tamper_checkpoint_after_manifest,manifest_config_hash_mismatch",
    [
        (8192, b"checkpoint", True, None, True, False, False),
        (8192, None, True, None, False, False, False),
        (8192, b"", True, None, False, False, False),
        (0, b"checkpoint", True, None, False, False, False),
        (-1, b"checkpoint", True, None, False, False, False),
        ("8192", b"checkpoint", True, None, False, False, False),
        (
            8192,
            b"checkpoint",
            False,
            "peak_trailing_dd,max_loss_stopped_trading",
            False,
            False,
            False,
        ),
        (8192, b"checkpoint", True, None, False, True, False),
        (8192, b"checkpoint", True, None, False, False, True),
    ],
)
def test_verify_run_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: object,
    checkpoint: bytes | None,
    train_ok: bool,
    gate_reason: str | None,
    expected: bool,
    tamper_checkpoint_after_manifest: bool,
    manifest_config_hash_mismatch: bool,
) -> None:
    run = tmp_path / "one" / "timestamped-run"
    run.mkdir(parents=True)
    config_text = '{"env":{"normalize":true}}\n'
    (run / "config.yaml").write_text(config_text, encoding="utf-8")
    cache_path = tmp_path / "feature-cache.parquet"
    cache_path.write_bytes(b"verified feature cache bytes")
    cache_hash = "a" * 16
    Path(str(cache_path) + ".hash").write_text(cache_hash + "\n", encoding="utf-8")
    (tmp_path / "one" / "resolved_config.json").write_text(
        json.dumps({"variant": "variant", "seed": 7, "steps": 8192}), encoding="utf-8"
    )
    identity = {"jobs": ["variant__seed7"], "steps": 8192}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 8192,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )
    feature_columns = ["close", "volume"]
    payload = {
        "timesteps_completed": steps,
        "timesteps": 8192,
        "seed": 7,
        "algo": "ppo",
        "test_sharpe": 0.5,
        "test_max_dd": 0.1,
        "test_trades": 12,
        "test_return": 0.2,
        "test_survived_full_year": True,
        "train_equity_ok": train_ok,
        "feature_cache_hash": cache_hash,
        "feature_cache_name": cache_path.name,
        "run_manifests": ["run_manifest.json"],
        "feature_columns": feature_columns,
        "feature_schema_sha256": hashlib.sha256(
            json.dumps(feature_columns, separators=(",", ":")).encode()
        ).hexdigest(),
        "effective_config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "action_space_width": 2,
        "observation_space_shapes": {"observation": [3]},
        "env_flags": {"normalize": True},
    }
    (run / "training_log.json").write_text(json.dumps(payload), encoding="utf-8")
    if gate_reason is not None:
        (run / "train_equity_gate.json").write_text(
            json.dumps({"ok": False, "reason": gate_reason}), encoding="utf-8"
        )
    if checkpoint is not None:
        (run / "model").mkdir()
        model_file = run / "model" / "ppo_final.zip"
        if checkpoint:
            with zipfile.ZipFile(model_file, "w") as archive:
                archive.writestr("checkpoint", checkpoint)
        else:
            model_file.write_bytes(checkpoint)
    model_file = run / "model" / "ppo_final.zip"
    checkpoint_hash = (
        hashlib.sha256(model_file.read_bytes()).hexdigest() if model_file.is_file() else "b" * 64
    )
    cache_sha256 = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "feature_cache": {
                    "path": str(cache_path),
                    "identity": cache_path.name,
                    "sha256": cache_hash,
                    "file_sha256": cache_sha256,
                },
                "checkpoint": {"sha256": checkpoint_hash},
                "config": {
                    "sha256": (
                        "c" * 64
                        if manifest_config_hash_mismatch
                        else hashlib.sha256(config_text.encode()).hexdigest()
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    if tamper_checkpoint_after_manifest:
        model_file.write_bytes(b"checkpoint changed after the run manifest was saved")
    fake_model = SimpleNamespace(
        num_timesteps=8192,
        action_space=SimpleNamespace(shape=(2,)),
        observation_space=SimpleNamespace(spaces={"observation": SimpleNamespace(shape=(3,))}),
    )
    from stable_baselines3 import PPO

    monkeypatch.setattr(PPO, "load", staticmethod(lambda *args, **kwargs: fake_model))
    success, reason = controller.verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        8192,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )
    assert success is expected
    if gate_reason is not None:
        assert reason == f"training risk-survival gate failed: {gate_reason}"
    if tamper_checkpoint_after_manifest:
        assert reason == "missing valid training record/checkpoint at requested 8192 steps"
    if manifest_config_hash_mismatch:
        assert reason == "missing valid training record/checkpoint at requested 8192 steps"
    if expected:
        Path(str(cache_path) + ".hash").write_text("c" * 16 + "\n", encoding="utf-8")
        assert not controller.verify_run_artifacts(
            tmp_path,
            "variant__seed7",
            8192,
            expected_fingerprint=fingerprint,
            expected_attempt=1,
        )[0]
        Path(str(cache_path) + ".hash").write_text(cache_hash + "\n", encoding="utf-8")
        cache_path.write_bytes(b"tampered cache bytes with same sidecar")
        assert not controller.verify_run_artifacts(
            tmp_path,
            "variant__seed7",
            8192,
            expected_fingerprint=fingerprint,
            expected_attempt=1,
        )[0]


@pytest.mark.parametrize(
    ("development_only", "test_numbers_present", "expected"),
    [
        (True, False, True),  # development-only run: test replay withheld, no test numbers
        (True, True, False),  # development-only run that carries test numbers is refused
        (False, False, False),  # locked report run without test numbers is refused
    ],
)
def test_verify_run_artifacts_admits_development_only_runs_without_test_numbers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    development_only: bool,
    test_numbers_present: bool,
    expected: bool,
) -> None:
    run = tmp_path / "one" / "timestamped-run"
    run.mkdir(parents=True)
    config_text = (
        json.dumps(
            {"env": {"normalize": True}, "evaluation": {"development_only": development_only}}
        )
        + "\n"
    )
    (run / "config.yaml").write_text(config_text, encoding="utf-8")
    cache_path = tmp_path / "feature-cache.parquet"
    cache_path.write_bytes(b"verified feature cache bytes")
    cache_hash = "a" * 16
    Path(str(cache_path) + ".hash").write_text(cache_hash + "\n", encoding="utf-8")
    (tmp_path / "one" / "resolved_config.json").write_text(
        json.dumps({"variant": "variant", "seed": 7, "steps": 8192}), encoding="utf-8"
    )
    identity = {"jobs": ["variant__seed7"], "steps": 8192}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 8192,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )
    feature_columns = ["close", "volume"]
    test_value = 0.5 if test_numbers_present else None
    payload = {
        "timesteps_completed": 8192,
        "timesteps": 8192,
        "seed": 7,
        "algo": "ppo",
        "oos_role": "development_only" if development_only else "final_report_only",
        "test_evaluation_status": "not_run",
        "test_sharpe": test_value,
        "test_max_dd": test_value,
        "test_trades": 12 if test_numbers_present else None,
        "test_return": test_value,
        "test_survived_full_year": True if test_numbers_present else None,
        "train_equity_ok": True,
        "feature_cache_hash": cache_hash,
        "feature_cache_name": cache_path.name,
        "run_manifests": ["run_manifest.json"],
        "feature_columns": feature_columns,
        "feature_schema_sha256": hashlib.sha256(
            json.dumps(feature_columns, separators=(",", ":")).encode()
        ).hexdigest(),
        "effective_config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "action_space_width": 2,
        "observation_space_shapes": {"observation": [3]},
        "env_flags": {"normalize": True},
    }
    (run / "training_log.json").write_text(json.dumps(payload), encoding="utf-8")
    (run / "model").mkdir()
    model_file = run / "model" / "ppo_final.zip"
    with zipfile.ZipFile(model_file, "w") as archive:
        archive.writestr("checkpoint", b"checkpoint")
    cache_sha256 = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "feature_cache": {
                    "path": str(cache_path),
                    "identity": cache_path.name,
                    "sha256": cache_hash,
                    "file_sha256": cache_sha256,
                },
                "checkpoint": {"sha256": hashlib.sha256(model_file.read_bytes()).hexdigest()},
                "config": {"sha256": hashlib.sha256(config_text.encode()).hexdigest()},
            }
        ),
        encoding="utf-8",
    )
    fake_model = SimpleNamespace(
        num_timesteps=8192,
        action_space=SimpleNamespace(shape=(2,)),
        observation_space=SimpleNamespace(spaces={"observation": SimpleNamespace(shape=(3,))}),
    )
    from stable_baselines3 import PPO

    monkeypatch.setattr(PPO, "load", staticmethod(lambda *args, **kwargs: fake_model))
    success, reason = controller.verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        8192,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )
    assert success is expected, reason
    if not expected:
        assert reason == "missing valid training record/checkpoint at requested 8192 steps"


def test_verify_run_artifacts_invalid_json(tmp_path: Path) -> None:
    run = tmp_path / "one" / "timestamped-run"
    run.mkdir(parents=True)
    (run / "training_log.json").write_text("{")
    assert (
        controller.verify_run_artifacts(
            tmp_path,
            "variant__seed7",
            8192,
            expected_fingerprint="b" * 64,
            expected_attempt=1,
        )[0]
        is False
    )


def test_verify_run_artifacts_rejects_attempt_provenance_mismatch(tmp_path: Path) -> None:
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 8192,
                "attempt": 1,
                "experiment_run_fingerprint": "a" * 64,
                "identity": {"jobs": ["variant__seed7"], "steps": 8192},
            }
        ),
        encoding="utf-8",
    )
    success, reason = controller.verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        8192,
        expected_fingerprint="b" * 64,
        expected_attempt=1,
    )
    assert success is False
    assert "attempt provenance" in reason


def test_verify_run_artifacts_rejects_identity_hash_mismatch(tmp_path: Path) -> None:
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 8192,
                "attempt": 1,
                "experiment_run_fingerprint": "a" * 64,
                "identity": {"jobs": ["variant__seed7"], "steps": 8192},
            }
        ),
        encoding="utf-8",
    )
    success, reason = controller.verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        8192,
        expected_fingerprint="a" * 64,
        expected_attempt=1,
    )
    assert success is False
    assert "identity does not match" in reason


@pytest.mark.parametrize(
    ("key", "provenance_changes"),
    [
        ("variant__seedx", {}),
        ("variant__seed7", {"variant": "other"}),
        ("variant__seed7", {"seed": "7"}),
        ("variant__seed7", {"seed": 8}),
    ],
)
def test_artifact_admission_rejects_malformed_variant_or_seed_lineage(
    tmp_path: Path, key: str, provenance_changes: dict[str, Any]
) -> None:
    identity = {"jobs": ["variant__seed7"], "steps": 100}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    provenance = {
        "run_key": "variant__seed7",
        "variant": "variant",
        "seed": 7,
        "requested_timesteps": 100,
        "attempt": 1,
        "experiment_run_fingerprint": fingerprint,
        "identity": identity,
        **provenance_changes,
    }
    (tmp_path / "attempt_provenance.json").write_text(json.dumps(provenance), encoding="utf-8")

    admitted, reason = controller.verify_run_artifacts(
        tmp_path,
        key,
        100,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )

    assert admitted is False
    assert reason == "attempt provenance does not match the expected experiment run"


def test_artifact_admission_requires_complete_training_and_checkpoint_artifacts(
    tmp_path: Path,
) -> None:
    identity = {"jobs": ["variant__seed7"], "steps": 100}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (tmp_path / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "run_key": "variant__seed7",
                "variant": "variant",
                "seed": 7,
                "requested_timesteps": 100,
                "attempt": 1,
                "experiment_run_fingerprint": fingerprint,
                "identity": identity,
            }
        ),
        encoding="utf-8",
    )

    admitted, reason = controller.verify_run_artifacts(
        tmp_path,
        "variant__seed7",
        100,
        expected_fingerprint=fingerprint,
        expected_attempt=1,
    )

    assert admitted is False
    assert reason == "missing valid training record/checkpoint at requested 100 steps"


def test_experiment_run_dry_run_rejects_invalid_evaluation_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "config" / "base").mkdir(parents=True)
    run_specs = root / "config" / "experiment_runs"
    run_specs.mkdir()
    (root / "config" / "base" / "default.yaml").write_text(
        "data:\n  split:\n    train_end: '2025-12-31'\n    test_start: '2026-01-01'\n",
        encoding="utf-8",
    )
    (root / "config" / "experiments.yaml").write_text(
        "variants:\n  - name: control\n", encoding="utf-8"
    )
    variant_file = run_specs / "variants.txt"
    variant_file.write_text("control\n", encoding="utf-8")
    spec_path = run_specs / "invalid-evaluation.yaml"
    spec_path.write_text(
        "experiment_run_id: invalid_evaluation\n"
        "variant_file: config/experiment_runs/variants.txt\n"
        "variants: [control]\n"
        "seeds: [7]\n"
        "timesteps: 100\n"
        "data_source: frames\n"
        "split:\n  train_end: '2025-12-31'\n  test_start: '2026-01-01'\n"
        "evaluation:\n  locked_oos_role: selection_acknowledged\n"
        "  deterministic: true\n  selection_allowed: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "ROOT", root)
    monkeypatch.setattr(controller, "resolve_worker_nodes", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["experiment_run_controller.py", "--experiment-run-spec", str(spec_path), "--dry-run"],
    )

    with pytest.raises(
        ValueError, match="report-only experiment split cannot be used for selection"
    ):
        controller.main()


def test_failed_attempt_artifacts_are_hashed_and_remain_terminal_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "config" / "base").mkdir(parents=True)
    (root / "config" / "experiment_runs").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "config" / "base" / "default.yaml").write_text(
        "data:\n  split:\n    train_end: '2025-12-31'\n    test_start: '2026-01-01'\n"
        "  raw_dir: data\n  m1_files: {}\n  tick_files: {}\n",
        encoding="utf-8",
    )
    (root / "config" / "experiments.yaml").write_text(
        "variants:\n  - name: test_variant\n", encoding="utf-8"
    )
    (root / "config" / "experiment_runs" / "variant_list.txt").write_text(
        "test_variant\n", encoding="utf-8"
    )
    spec_path = root / "config" / "experiment_runs" / "test.yaml"
    spec_path.write_text(
        "schema_version: 1\n"
        "experiment_run_id: test_failed_attempt_resume\n"
        "variant_file: config/experiment_runs/variant_list.txt\n"
        "variants: [test_variant]\n"
        "seeds: [7]\n"
        "timesteps: 2\n"
        "data_source: frames\n"
        "split:\n  train_end: '2025-12-31'\n  test_start: '2026-01-01'\n"
        "evaluation:\n  locked_oos_role: final_report_only\n  selection_allowed: false\n  deterministic: true\n",
        encoding="utf-8",
    )
    worker = root / "fake_worker.py"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import os\nfrom pathlib import Path\nimport sys\n"
        "out = Path(os.environ['OUT_DIR'])\n"
        "(out / 'training_log.json').write_text('{\\\"attempt\\\":true}')\n"
        "(out / 'model').mkdir()\n"
        "(out / 'model' / 'ppo_final.zip').write_bytes(b'preserved diagnostic bytes')\n"
        "sys.exit(int((Path(__file__).parent.parent / 'worker_exit_code').read_text()))\n",
        encoding="utf-8",
    )
    worker.chmod(0o755)
    exit_code = root.parent / "worker_exit_code"
    exit_code.write_text("7", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Codex Test"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "config", "user.email", "codex-test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)

    monkeypatch.setattr(controller, "ROOT", root)
    monkeypatch.setattr(
        controller,
        "available_resources",
        lambda: {"cpu_affinity": 16, "cpu_ids": list(range(16)), "memory_limit_bytes": 0},
    )
    monkeypatch.setattr(
        controller,
        "runtime_metadata",
        lambda: {"python": "3.12", "machine": "x86_64", "packages": {}, "gpu": "test"},
    )
    monkeypatch.setattr(controller.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_run_controller.py",
            "--experiment-run-spec",
            str(spec_path),
            "--test-worker",
            str(worker),
            "--dag-max-attempts",
            "1",
        ],
    )
    cast(Any, controller).STOP = False
    assert controller.main() == 1

    out = root / "outputs" / "gpu_experiment_runs" / "test_failed_attempt_resume"
    assert (out / "reports" / "experiment_run_results_summary.json").is_file()
    assert (out / "reports" / "experiment_run_results_summary.md").is_file()
    first_manifest = controller.read_manifest(out / "experiment_run.json")
    source_snapshot = first_manifest["source_snapshot"]
    snapshot_valid, snapshot_reason = controller.verify_experiment_run_source_snapshot(
        out / source_snapshot["path"], source_snapshot
    )
    assert snapshot_valid, snapshot_reason
    first = first_manifest["jobs"][0]
    assert first["status"] == "failed"
    assert first["exit_code"] == 7
    assert first["attempts"] == 1
    assert (
        first["artifact_hashes"]["training_log.json"]
        == hashlib.sha256(b'{"attempt":true}').hexdigest()
    )
    assert "model/ppo_final.zip" in first["artifact_hashes"]
    failure = json.loads((out / "logs" / "failures" / "summary.jsonl").read_text().splitlines()[0])
    assert "worker exited with code 7" in failure["reason"]
    assert failure["artifact_hashes"] == first["artifact_hashes"]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_run_controller.py",
            "--experiment-run-spec",
            str(spec_path),
            "--test-worker",
            str(worker),
            "--resume",
        ],
    )
    cast(Any, controller).STOP = False
    assert controller.main() == 1
    resumed = controller.read_manifest(out / "experiment_run.json")["jobs"][0]
    assert resumed["status"] == "failed"
    assert resumed["attempts"] == 1
    assert (
        out / "runs" / "attempts" / "test_variant__seed7" / "attempt1" / "attempt_provenance.json"
    ).is_file()
    assert not (out / "runs" / "attempts" / "test_variant__seed7" / "attempt2").exists()

    snapshot_path = out / source_snapshot["path"]
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot_path.write_bytes(snapshot_bytes[:-1] + bytes([snapshot_bytes[-1] ^ 1]))
    with pytest.raises(RuntimeError, match="experiment run source snapshot invalid"):
        controller.main()


def test_latest_resumable_checkpoint_requires_matching_attempt_and_fingerprint(
    tmp_path: Path,
) -> None:
    key = "variant__seed7"
    fingerprint = "a" * 64
    attempt = tmp_path / "runs" / "attempts" / key / "attempt2"
    model = attempt / "model"
    model.mkdir(parents=True)
    (attempt / "attempt_provenance.json").write_text(
        json.dumps(
            {
                "experiment_run_fingerprint": fingerprint,
                "run_key": key,
                "attempt": 2,
            }
        ),
        encoding="utf-8",
    )
    for steps in (1_000_000, 3_000_000):
        with zipfile.ZipFile(model / f"ppo_ckpt_{steps}_steps.zip", "w") as archive:
            archive.writestr("checkpoint", str(steps))

    checkpoint = controller.latest_resumable_checkpoint(tmp_path, key, 2, fingerprint)

    assert checkpoint == model / "ppo_ckpt_3000000_steps.zip"
    assert controller.latest_resumable_checkpoint(tmp_path, key, 2, "b" * 64) is None


def test_archived_bootstrap_checkpoint_rejects_changed_lineage_copy(tmp_path: Path) -> None:
    source = tmp_path / "parent" / "model" / "ppo_ckpt_1000_steps.zip"
    source.parent.mkdir(parents=True)
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("data", '{"num_timesteps":1000}')
    run_dir = tmp_path / "successor"
    checkpoint = {
        "variant__seed7": {
            "checkpoint_path": str(source),
            "checkpoint_sha256": controller.sha256_file(source),
        }
    }

    archived = controller.archive_initial_checkpoints(run_dir, checkpoint)
    assert controller.archive_initial_checkpoints(run_dir, checkpoint) == archived

    archived_path = archived["variant__seed7"]
    archived_path.write_bytes(b"changed bootstrap checkpoint")
    with pytest.raises(RuntimeError, match="archived bootstrap checkpoint changed"):
        controller.archive_initial_checkpoints(run_dir, checkpoint)


def test_experiment_run_source_files_include_untracked_runtime_modules(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    tracked = root / "configuration" / "tracked.py"
    untracked = root / "configuration" / "runtime_module.py"
    decisioning = root / "decisioning" / "observations.py"
    learning = root / "learning" / "policy.py"
    catalog = root / "config" / "variant_catalog.yaml"
    documentation = root / "docs" / "mutable_status.md"
    tracked.parent.mkdir()
    tracked.write_text("VALUE = 1\n", encoding="utf-8")
    untracked.write_text("VALUE = 2\n", encoding="utf-8")
    decisioning.parent.mkdir()
    decisioning.write_text("VALUE = 3\n", encoding="utf-8")
    learning.parent.mkdir()
    learning.write_text("VALUE = 4\n", encoding="utf-8")
    catalog.parent.mkdir(parents=True)
    catalog.write_text("families: []\n", encoding="utf-8")
    documentation.parent.mkdir()
    documentation.write_text("status updates do not alter runtime identity\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "configuration/tracked.py"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "learning/policy.py"], check=True)

    sources = controller.experiment_run_source_files(root)

    assert tracked.resolve() in sources
    assert untracked.resolve() in sources
    assert decisioning.resolve() in sources
    assert learning.resolve() in sources
    assert catalog.resolve() in sources
    assert documentation.resolve() not in sources


def test_comparison_family_dry_run_expands_every_arm_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from experiments.variants import catalog

    root = tmp_path / "repo"
    (root / "config" / "base").mkdir(parents=True)
    run_specs = root / "config" / "experiment_runs"
    run_specs.mkdir()
    (root / "config" / "base" / "default.yaml").write_text(
        "data:\n  split:\n    train_end: '2025-12-31'\n    test_start: '2026-01-01'\n",
        encoding="utf-8",
    )
    (root / "config" / "experiments.yaml").write_text(
        "variants:\n  - name: control\n  - name: treatment\n", encoding="utf-8"
    )
    spec_path = run_specs / "comparison.yaml"
    spec_path.write_text(
        "experiment_run_id: test_comparison\n"
        "variant_family: test_comparison\n"
        "seeds: [42, 43]\n"
        "timesteps: 1000\n"
        "split:\n  train_end: '2025-12-31'\n  test_start: '2026-01-01'\n"
        "evaluation:\n  locked_oos_role: final_report_only\n  deterministic: true\n",
        encoding="utf-8",
    )
    family = {
        "id": "test_comparison",
        "domain": "representation",
        "title": "Matched history comparison",
        "comparison_type": "matched",
        "entries": [
            {"variant": "control", "label": "Control", "role": "control"},
            {"variant": "treatment", "label": "History", "role": "treatment"},
        ],
    }
    monkeypatch.setattr(catalog, "resolve_family", lambda _family_id: family)
    monkeypatch.setattr(controller, "ROOT", root)
    monkeypatch.setattr(controller, "resolve_worker_nodes", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["experiment_run_controller.py", "--experiment-run-spec", str(spec_path), "--dry-run"],
    )

    assert controller.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["runs"] == 4
    assert output["total_timesteps"] == 4_000
    assert output["variant_family"]["domain"] == "representation"
    assert output["variant_file"] is None


def test_comparison_families_share_one_run_and_deduplicate_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from experiments.variants import catalog

    root = tmp_path / "repo"
    (root / "config" / "base").mkdir(parents=True)
    run_specs = root / "config" / "experiment_runs"
    run_specs.mkdir()
    (root / "config" / "base" / "default.yaml").write_text(
        "data:\n  split:\n    train_end: '2025-12-31'\n    test_start: '2026-01-01'\n",
        encoding="utf-8",
    )
    (root / "config" / "experiments.yaml").write_text(
        "variants:\n  - name: control\n  - name: data_treatment\n  - name: risk_treatment\n",
        encoding="utf-8",
    )
    spec_path = run_specs / "combined_comparisons.yaml"
    spec_path.write_text(
        "experiment_run_id: combined_study\n"
        "comparison_families: [data_effect, risk_effect]\n"
        "seeds: [42, 43]\n"
        "timesteps: 1000\n"
        "split:\n  train_end: '2025-12-31'\n  test_start: '2026-01-01'\n"
        "evaluation:\n  locked_oos_role: final_report_only\n  deterministic: true\n",
        encoding="utf-8",
    )
    families = {
        "data_effect": {
            "id": "data_effect",
            "domain": "data",
            "title": "Data comparison",
            "entries": [
                {"variant": "control", "label": "A", "role": "control"},
                {"variant": "data_treatment", "label": "B", "role": "treatment"},
            ],
        },
        "risk_effect": {
            "id": "risk_effect",
            "domain": "trading",
            "title": "Risk comparison",
            "entries": [
                {"variant": "control", "label": "A", "role": "control"},
                {"variant": "risk_treatment", "label": "C", "role": "treatment"},
            ],
        },
    }
    monkeypatch.setattr(catalog, "resolve_family", lambda family_id: families[family_id])
    monkeypatch.setattr(controller, "ROOT", root)
    monkeypatch.setattr(controller, "resolve_worker_nodes", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_run_controller.py",
            "--experiment-run-spec",
            str(spec_path),
            "--dry-run",
        ],
    )

    assert controller.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["runs"] == 6
    assert output["total_timesteps"] == 6_000
    assert output["variant_family"] is None
    assert [family["id"] for family in output["comparison_families"]] == [
        "data_effect",
        "risk_effect",
    ]


def test_experiment_run_evaluation_rejects_selection_on_report_only_split() -> None:
    evaluation = {
        "locked_oos_role": "selection_acknowledged",
        "locked_oos_exposure": "previously_inspected_holdout",
        "selection_allowed": True,
        "deterministic": True,
    }

    with pytest.raises(
        ValueError, match="report-only experiment split cannot be used for selection"
    ):
        controller.validate_experiment_run_evaluation(evaluation)


def test_experiment_run_evaluation_accepts_sampled_policy_actions() -> None:
    evaluation = {
        "locked_oos_role": "final_report_only",
        "locked_oos_exposure": "previously_inspected_holdout",
        "selection_allowed": False,
        "deterministic": False,
    }

    assert controller.validate_experiment_run_evaluation(evaluation)["deterministic"] is False


def test_experiment_run_evaluation_rejects_selection_on_unexposed_holdout() -> None:
    evaluation = {
        "locked_oos_role": "selection_acknowledged",
        "selection_allowed": True,
        "deterministic": True,
    }

    with pytest.raises(
        ValueError, match="report-only experiment split cannot be used for selection"
    ):
        controller.validate_experiment_run_evaluation(evaluation)


def test_checkpoint_map_cli_writes_filtered_variants_and_seed_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text("# comment\n\nalpha\nbeta\n", encoding="utf-8")
    output = repository / "checkpoint_map.json"
    sources = [tmp_path / "parent-a", tmp_path / "parent-b"]
    captured: dict[str, object] = {}

    def build_map(
        source_dirs: list[Path], required_keys: set[str], target_steps: int
    ) -> dict[str, object]:
        captured["source_dirs"] = source_dirs
        captured["required_keys"] = required_keys
        captured["target_steps"] = target_steps
        return {"schema_version": 1, "checkpoints": []}

    monkeypatch.setattr(checkpoints, "ROOT", repository)
    monkeypatch.setattr(checkpoints, "build_initial_checkpoint_map", build_map)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checkpoints.py",
            "--source-experiment-run",
            str(sources[0]),
            "--source-experiment-run",
            str(sources[1]),
            "--variant-file",
            str(variant_file),
            "--seeds",
            "7, 8 9",
            "--timesteps",
            "12000",
            "--output",
            str(output),
        ],
    )

    assert checkpoints.main() == 0

    assert captured == {
        "source_dirs": sources,
        "required_keys": {
            "alpha__seed7",
            "alpha__seed8",
            "alpha__seed9",
            "beta__seed7",
            "beta__seed8",
            "beta__seed9",
        },
        "target_steps": 12000,
    }
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "checkpoints": [],
        "target_run_keys": [
            "alpha__seed7",
            "alpha__seed8",
            "alpha__seed9",
            "beta__seed7",
            "beta__seed8",
            "beta__seed9",
        ],
    }
    assert not output.with_name("checkpoint_map.json.tmp").exists()
    assert json.loads(capsys.readouterr().out) == {"output": str(output), "run_keys": 6}


@pytest.mark.parametrize(
    ("variant_contents", "seeds"),
    [("# only comment\n", "1"), ("alpha\nalpha\n", "1"), ("alpha\n", "  ")],
)
def test_checkpoint_map_cli_rejects_empty_or_duplicate_design(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant_contents: str,
    seeds: str,
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text(variant_contents, encoding="utf-8")
    output = repository / "checkpoint_map.json"
    monkeypatch.setattr(checkpoints, "ROOT", repository)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checkpoints.py",
            "--source-experiment-run",
            str(tmp_path / "parent"),
            "--variant-file",
            str(variant_file),
            "--seeds",
            seeds,
            "--timesteps",
            "100",
            "--output",
            str(output),
        ],
    )

    with pytest.raises(ValueError, match="variant file or seed list is empty or duplicated"):
        checkpoints.main()

    assert not output.exists()


def test_checkpoint_map_cli_rejects_output_outside_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text("alpha\n", encoding="utf-8")
    outside_output = tmp_path / "outside.json"
    monkeypatch.setattr(checkpoints, "ROOT", repository)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checkpoints.py",
            "--source-experiment-run",
            str(tmp_path / "parent"),
            "--variant-file",
            str(variant_file),
            "--seeds",
            "1",
            "--timesteps",
            "100",
            "--output",
            str(outside_output),
        ],
    )

    with pytest.raises(
        ValueError, match="checkpoint map output must be stored inside this repository"
    ):
        checkpoints.main()

    assert not outside_output.exists()


def test_checkpoint_map_cli_refuses_to_replace_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text("alpha\n", encoding="utf-8")
    output = repository / "checkpoint_map.json"
    output.write_text("preserve this map\n", encoding="utf-8")
    monkeypatch.setattr(checkpoints, "ROOT", repository)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checkpoints.py",
            "--source-experiment-run",
            str(tmp_path / "parent"),
            "--variant-file",
            str(variant_file),
            "--seeds",
            "1",
            "--timesteps",
            "100",
            "--output",
            str(output),
        ],
    )

    with pytest.raises(FileExistsError, match="refusing to replace existing checkpoint map"):
        checkpoints.main()

    assert output.read_text(encoding="utf-8") == "preserve this map\n"


def test_checkpoint_map_script_reports_invalid_seed_as_cli_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text("alpha\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checkpoints.py",
            "--source-experiment-run",
            str(tmp_path / "parent"),
            "--variant-file",
            str(variant_file),
            "--seeds",
            "not-a-seed",
            "--timesteps",
            "100",
            "--output",
            str(tmp_path / "checkpoint_map.json"),
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(Path(checkpoints.__file__)), run_name="__main__")

    assert "ERROR: invalid literal for int() with base 10: 'not-a-seed'" in capsys.readouterr().err


def test_baseline_cache_rebuild_refuses_an_incomplete_existing_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    cache_path = repository / baseline_cache_rebuild.LEGACY_BASELINE_CACHE
    cache_path.parent.mkdir(parents=True)
    cache_path.write_bytes(b"current cache")
    Path(f"{cache_path}.hash").write_text("old-hash\n", encoding="utf-8")
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    (backup_dir / cache_path.name).write_bytes(b"partial backup")
    report_path = tmp_path / "report.json"
    cfg = SimpleNamespace(data=SimpleNamespace(primary="US100.cash", secondary="US500.cash"))
    resolved = {
        "base_config": "config/base/default.yaml",
        "strategy": "baseline",
        "overrides": [],
    }

    monkeypatch.setattr(baseline_cache_rebuild, "ROOT", repository)
    monkeypatch.setattr(baseline_cache_rebuild, "resolve_variant", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(baseline_cache_rebuild, "load_merged_config", lambda args: cfg)
    monkeypatch.setattr(
        baseline_cache_rebuild,
        "run_pipeline",
        lambda *args, **kwargs: pytest.fail("an incomplete backup must stop before data loading"),
    )

    with pytest.raises(FileExistsError, match="incomplete existing cache backup"):
        baseline_cache_rebuild.rebuild(backup_dir, report_path)

    assert (backup_dir / cache_path.name).read_bytes() == b"partial backup"
    assert not (backup_dir / Path(f"{cache_path}.hash").name).exists()
    assert not report_path.exists()


def test_baseline_cache_rebuild_cli_resolves_paths_and_prints_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    captured: dict[str, Path] = {}
    report = {"status": "passed", "variant": "ladder_a0_flat"}

    def fake_rebuild(backup_dir: Path, report_path: Path) -> dict[str, Any]:
        captured["backup_dir"] = backup_dir
        captured["report_path"] = report_path
        return report

    monkeypatch.setattr(baseline_cache_rebuild, "rebuild", fake_rebuild)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baseline_cache_rebuild.py",
            "--backup-dir",
            "backup",
            "--report",
            "reports/rebuild.json",
        ],
    )

    assert baseline_cache_rebuild.main() == 0

    assert captured == {
        "backup_dir": (tmp_path / "backup").resolve(),
        "report_path": (tmp_path / "reports/rebuild.json").resolve(),
    }
    assert json.loads(capsys.readouterr().out) == report


def test_experiment_run_cli_rejects_unsafe_run_id_before_creating_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    monkeypatch.setattr(controller, "ROOT", repository)
    monkeypatch.setattr(
        sys,
        "argv",
        ["experiment_run_controller.py", "--experiment-run-id", "../outside"],
    )

    with pytest.raises(ValueError, match="unsafe experiment run id"):
        controller.main()

    assert not (repository / "outputs").exists()


def test_experiment_run_cli_rejects_spec_outside_repository_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    external_spec = tmp_path / "external.yaml"
    monkeypatch.setattr(controller, "ROOT", repository)
    monkeypatch.setattr(
        sys,
        "argv",
        ["experiment_run_controller.py", "--experiment-run-spec", str(external_spec)],
    )

    with pytest.raises(ValueError, match="experiment run spec must be stored inside"):
        controller.main()

    assert not external_spec.exists()
    assert not (repository / "outputs").exists()


def test_experiment_run_package_entrypoint_delegates_to_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments.runs import execution, run_experiment

    calls: list[str] = []

    def main() -> int:
        calls.append("main")
        return 0

    monkeypatch.setattr(execution, "main", main)

    assert run_experiment() == 0
    assert calls == ["main"]


def test_runtime_metadata_records_installed_and_missing_packages_and_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def version(name: str) -> str:
        if name == "pyyaml":
            raise runtime_metadata.__dict__["importlib"].metadata.PackageNotFoundError(name)
        return f"{name}-version"

    monkeypatch.setattr(runtime_metadata.__dict__["importlib"].metadata, "version", version)
    monkeypatch.setattr(
        runtime_metadata.__dict__["subprocess"],
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="GPU 0, GPU-uuid, 1.2"),
    )

    result = runtime_metadata.runtime_metadata()

    assert result["packages"]["numpy"] == "numpy-version"
    assert result["packages"]["pyyaml"] is None
    assert result["gpu"] == "GPU 0, GPU-uuid, 1.2"
    assert result["machine"]


@pytest.mark.parametrize(
    "error",
    [
        OSError("nvidia-smi missing"),
        runtime_metadata.__dict__["subprocess"].TimeoutExpired("nvidia-smi", 10),
    ],
)
def test_runtime_metadata_treats_unavailable_gpu_probe_as_empty(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(
        runtime_metadata.__dict__["importlib"].metadata, "version", lambda name: name
    )

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(runtime_metadata.__dict__["subprocess"], "run", fail)

    assert runtime_metadata.runtime_metadata()["gpu"] == ""


def test_runtime_metadata_ignores_failed_gpu_probe_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime_metadata.__dict__["importlib"].metadata, "version", lambda name: name
    )
    monkeypatch.setattr(
        runtime_metadata.__dict__["subprocess"],
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout="partial output"),
    )

    assert runtime_metadata.runtime_metadata()["gpu"] == ""


def test_state_store_validates_and_expands_explicit_variants(tmp_path: Path) -> None:
    args = argparse.Namespace(seeds="42, 7", timesteps=10, workers=2, n_envs=4)

    jobs = state_store.validate_inputs(args, ["baseline", "candidate_1"])

    assert [job["key"] for job in jobs] == [
        "baseline__seed42",
        "baseline__seed7",
        "candidate_1__seed42",
        "candidate_1__seed7",
    ]
    with pytest.raises(ValueError, match="unsafe variant"):
        state_store.validate_inputs(args, ["../outside"])
    with pytest.raises(ValueError, match="duplicate variants"):
        state_store.validate_inputs(args, ["same", "same"])
    with pytest.raises(ValueError, match="variant list empty"):
        state_store.validate_inputs(args, [])
    with pytest.raises(ValueError, match="seeds empty or duplicate"):
        state_store.validate_inputs(argparse.Namespace(**(vars(args) | {"seeds": "42,42"})), ["v"])
    with pytest.raises(ValueError, match="must be positive"):
        state_store.validate_inputs(argparse.Namespace(**(vars(args) | {"timesteps": 0})), ["v"])


def test_state_store_reads_variants_from_comment_aware_file(tmp_path: Path) -> None:
    variant_file = tmp_path / "variants.txt"
    variant_file.write_text("# comment\n baseline \n\ncandidate_2\n", encoding="utf-8")
    args = argparse.Namespace(
        variant_file=variant_file,
        seeds="1",
        timesteps=10,
        workers=1,
        n_envs=1,
    )

    jobs = state_store.validate_inputs(args)

    assert [job["variant"] for job in jobs] == ["baseline", "candidate_2"]


def test_state_store_atomic_json_record_and_manifest_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    events = tmp_path / "events.jsonl"
    state_store.atomic_json(target, {"status": "pending"})
    state_store.record(events, {"job": "candidate__seed42", "status": "started"})

    assert state_store.read_manifest(target) == {"status": "pending"}
    record = json.loads(events.read_text(encoding="utf-8"))
    assert record["job"] == "candidate__seed42"
    assert record["status"] == "started"
    assert record["timestamp"].endswith("+00:00")
