from __future__ import annotations

import json
import subprocess as system_subprocess
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from experiments.runs import survival_run_dispatcher as dispatcher
from training.artifacts.checkpoint_resume import write_checkpoint_receipt
from training.artifacts.walk_forward import fold_identity_sha256


def _clean_source(monkeypatch: pytest.MonkeyPatch, commit: str) -> None:
    monkeypatch.setattr(
        dispatcher,
        "_source_identity",
        lambda _root: {"commit": commit, "dirty": False, "dirty_files": []},
    )


def _admitted_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dispatcher,
        "_capacity_lock",
        lambda _root, _configs, _capacity_lock_path=None: {
            "lock_path": "test-capacity-lock.json",
            "lock_sha256": "0" * 64,
            "full_wall_fps": 8_000.0,
            "rate_reserve_factor": 0.8,
            "single_fit_hours_at_reserve": 4.5,
            "single_fit_hours_at_measured_rate": 3.25,
            "fit_admission_limit_hours": 5.5,
            "minimum_cpus": 40,
            "minimum_memory_bytes": 512 * 1024**3,
            "workers_total": 24,
            "workers_per_arm": 6,
            "workers_per_gpu": 12,
            "gh200_count": 2,
            "fit_count": 24,
            "walk_forward_retraining_fits": 0,
            "finalizer_count": 0,
            "transitions_total": 77_070_336,
            "qualification_disposition": "deferred_no_eligible_non_exposed_window",
        },
    )


def _synthetic_bundle_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dispatcher,
        "_data_identities",
        lambda root: {
            arm: {
                "bundle_path": str(root / "fixture-bundles" / arm),
                "manifest_sha256": "1" * 64,
            }
            for arm in dispatcher.ARMS
        },
    )


def _capacity_lock_record(
    configs: dict[str, Path], *, workers_total: int, aggregate_fps: float, cpus: int, memory: str
) -> dict[str, Any]:
    workers_per_gpu = workers_total // 2
    workers_per_arm = workers_total // len(dispatcher.ARMS)
    return {
        "status": "CAPACITY_PASS_FOR_REGISTERED_SCOPE",
        "h04": {
            "workers_total": workers_total,
            "workers_per_gpu": workers_per_gpu,
            "allocated_resources": {"gh200": 2},
            "all_workers_completed": True,
            "validated_worker_count": workers_total,
            "config_hashes": {arm: dispatcher._sha256(config) for arm, config in configs.items()},
            "steps_per_worker": 262_144,
            "full_wall_aggregate_fps": aggregate_fps,
        },
        "capacity_calculation": {
            "passes_matrix_capacity_gate": True,
            "rate_reserve_factor": 0.8,
            "available_fit_window_after_margins_hours": 5.5,
        },
        "scope": {
            "arms": list(dispatcher.ARMS),
            "seeds_per_arm": 6,
            "fits_per_arm": 6,
            "fits_total": 24,
            "transitions_per_fit": 3_211_264,
            "transitions_total": 77_070_336,
            "walk_forward_retraining_fits": 0,
        },
        "planned_h07_resources": {
            "nodes": 1,
            "cpus": cpus,
            "gh200": 2,
            "workers_total": workers_total,
            "workers_per_arm": workers_per_arm,
            "workers_per_gpu": workers_per_gpu,
            "memory": memory,
        },
        "evaluation_window_gate": {
            "separate_non_exposed_development_validation_window_registered": False
        },
    }


def test_campaign_plan_is_exact_approved_q0_bc_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    commit = "a" * 40
    _clean_source(monkeypatch, commit)
    _admitted_capacity(monkeypatch)
    _synthetic_bundle_identities(monkeypatch)

    plan = dispatcher.build_campaign_plan(dispatcher.ROOT, "plan2-h07-test", source_commit=commit)

    fits = [unit for unit in plan["work_units"] if unit["kind"] == "fit"]
    finalizers = [unit for unit in plan["work_units"] if unit["kind"] == "finalize"]
    assert plan["arms"] == [
        "q0_control",
        "q0_canonical",
        "representation_b",
        "representation_c",
    ]
    assert plan["seeds"] == [42, 43, 44, 45, 46, 47]
    assert len(fits) == 24
    assert len(finalizers) == 0
    assert all(unit["requested_transitions"] == 3_211_264 for unit in fits)
    assert all(
        unit["checkpoint_identity"]["source_commit"] == commit
        and unit["checkpoint_identity"]["config_sha256"] == unit["config_sha256"]
        for unit in fits
    )
    assert {unit["phase"] for unit in fits} == {"train_seed"}
    assert not any("representation_a" in json.dumps(unit) for unit in plan["work_units"])
    assert len({unit["output_relpath"] for unit in plan["work_units"]}) == 24
    assert plan["fit_count"] == 24
    assert plan["finalizer_count"] == 0
    assert plan["transitions_total"] == 77_070_336
    assert plan["qualification_disposition"] == "deferred_no_eligible_non_exposed_window"
    assert plan["worker_limits"]["workers_total"] == 24
    assert plan["worker_limits"]["workers_per_arm"] == 6
    assert plan["worker_limits"]["workers_per_gpu"] == 12
    assert plan["worker_limits"]["minimum_cpus"] == 40
    assert plan["worker_limits"]["minimum_memory_bytes"] == 512 * 1024**3
    assert plan["capacity_lock"]["full_wall_fps"] > 4_460
    assert plan["worker_limits"]["supported_layouts"] == [
        {"nodes": 1, "gpus_per_node": 2, "manager_tasks": 1, "workers_per_node": 24}
    ]


def test_campaign_plan_uses_registered_fold_capacity_lock_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = "f" * 40
    _clean_source(monkeypatch, commit)
    _synthetic_bundle_identities(monkeypatch)
    configs = dispatcher._arm_config_paths(dispatcher.ROOT)
    lock = _capacity_lock_record(
        configs, workers_total=24, aggregate_fps=6_500.0, cpus=40, memory="512G"
    )
    scope = lock["scope"]
    scope["fits_per_arm"] = 36
    scope["fits_total"] = 144
    scope["walk_forward_retraining_fits"] = 120
    scope["transitions_total"] = 144 * dispatcher.TRANSITIONS_PER_FIT
    capacity_path = tmp_path / "capacity-lock.json"
    capacity_path.write_text(json.dumps(lock), encoding="utf-8")

    plan = dispatcher.build_campaign_plan(
        dispatcher.ROOT,
        "fold-capacity-test",
        source_commit=commit,
        capacity_lock_path=capacity_path,
    )

    fits = [unit for unit in plan["work_units"] if unit["kind"] == "fit"]
    finalizers = [unit for unit in plan["work_units"] if unit["kind"] == "finalize"]
    assert len(fits) == 144
    assert len(finalizers) == 4
    assert plan["walk_forward"]["retraining_fits"] == 120
    assert plan["qualification_disposition"] == "pending_registered_walk_forward_validation"
    assert plan["capacity_lock"]["lock_path"] == str(capacity_path)
    assert plan["capacity_lock"]["lock_sha256"] == dispatcher._sha256(capacity_path)


def test_plan_refuses_dirty_or_mismatched_source_before_planning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "b" * 40
    monkeypatch.setattr(
        dispatcher,
        "_source_identity",
        lambda _root: {"commit": commit, "dirty": True, "dirty_files": ["x.py"]},
    )
    with pytest.raises(ValueError, match="clean source"):
        dispatcher.build_campaign_plan(dispatcher.ROOT, "plan2-h07-test", source_commit=commit)

    _clean_source(monkeypatch, commit)
    _admitted_capacity(monkeypatch)
    _synthetic_bundle_identities(monkeypatch)
    with pytest.raises(ValueError, match="source commit"):
        dispatcher.build_campaign_plan(dispatcher.ROOT, "plan2-h07-test", source_commit="c" * 40)


@pytest.mark.parametrize("campaign_id", ["../escape", "/tmp/run", "", "bad/name"])
def test_campaign_id_must_be_a_safe_single_component(
    monkeypatch: pytest.MonkeyPatch, campaign_id: str
) -> None:
    commit = "d" * 40
    _clean_source(monkeypatch, commit)
    with pytest.raises(ValueError, match="campaign id"):
        dispatcher.build_campaign_plan(dispatcher.ROOT, campaign_id, source_commit=commit)


def test_campaign_status_keeps_completed_training_distinct_from_deferred_qualification(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "campaign"
    (run_dir / "work_units").mkdir(parents=True)
    (run_dir / "campaign.json").write_text(
        json.dumps(
            {
                "campaign_id": "qualification-deferred",
                "plan_sha256": "a" * 64,
                "qualification_disposition": "deferred_no_eligible_non_exposed_window",
                "work_units": [{"unit_id": "seed-42"}],
            }
        )
    )
    (run_dir / "work_units/seed-42.json").write_text(json.dumps({"status": "completed"}))

    status = dispatcher.verify_campaign(run_dir)

    assert status["complete"] is True
    assert status["training_work_complete"] is True
    assert status["qualification_disposition"] == "deferred_no_eligible_non_exposed_window"


def test_confirmatory_command_has_exact_identity_and_no_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "e" * 40
    _clean_source(monkeypatch, commit)
    _admitted_capacity(monkeypatch)
    _synthetic_bundle_identities(monkeypatch)
    plan = dispatcher.build_campaign_plan(dispatcher.ROOT, "plan2-h07-test", source_commit=commit)
    unit = next(
        item
        for item in plan["work_units"]
        if item["arm"] == "representation_b"
        and item["kind"] == "fit"
        and item["phase"] == "train_seed"
        and item["seed"] == 42
    )
    command = dispatcher.build_training_command(unit, plan, python="/venv/bin/python")

    assert command[:3] == ["/venv/bin/python", "-m", "training.runner.training"]
    assert "--confirmatory" in command
    assert "--confirmatory-arm" in command
    assert command[command.index("--confirmatory-arm") + 1] == "representation_b"
    assert command[command.index("--survival-campaign-phase") + 1] == "train_seed"
    assert command[command.index("--survival-campaign-seed") + 1] == "42"
    assert "--survival-campaign-fold" not in command
    assert "--resume-checkpoint" not in command
    assert command[command.index("--expected-source-commit") + 1] == commit
    assert command[command.index("--survival-campaign-id") + 1] == plan["campaign_id"]
    assert command[command.index("--expected-data-manifest-sha256") + 1] == unit["manifest_sha256"]
    assert "srun" not in command
    assert not any("=" in token and token.split("=", 1)[0].count(".") for token in command)
    with pytest.raises(ValueError, match="partial resumes are disabled"):
        dispatcher.build_training_command(
            {**unit, "resume_checkpoint": "/campaign/checkpoints/partial.zip"},
            plan,
            python="/venv/bin/python",
        )
    with pytest.raises(ValueError, match="data manifest hash"):
        dispatcher.build_training_command(
            {**unit, "manifest_sha256": "f" * 64}, plan, python="/venv/bin/python"
        )


def test_capacity_lock_admits_atomic_fit_at_measured_rate_within_allocation_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = dispatcher._arm_config_paths(dispatcher.ROOT)
    lock = _capacity_lock_record(
        configs, workers_total=24, aggregate_fps=6_500.0, cpus=40, memory="512G"
    )
    path = tmp_path / "capacity-lock.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(dispatcher, "CAPACITY_LOCK_PATH", path)

    admitted = dispatcher._capacity_lock(dispatcher.ROOT, configs)

    assert admitted["single_fit_hours_at_reserve"] > 3.5
    assert admitted["single_fit_hours_at_measured_rate"] < 3.5
    assert admitted["fit_admission_limit_hours"] == pytest.approx(
        admitted["single_fit_hours_at_reserve"]
        + lock["capacity_calculation"].get("startup_and_drain_margin_hours", 0.5)
    )
    assert admitted["fit_admission_limit_hours"] < 5.5
    assert admitted["retry_mode"] == "fresh_from_seed_after_verified_timeout"
    assert admitted["minimum_cpus"] == 40
    assert admitted["minimum_memory_bytes"] == 512 * 1024**3


def test_capacity_lock_follows_registered_scope_and_measured_worker_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = {arm: tmp_path / f"{arm}.yaml" for arm in dispatcher.ARMS}
    for config in configs.values():
        config.write_text("config: registered\n", encoding="utf-8")
    lock = _capacity_lock_record(
        configs, workers_total=16, aggregate_fps=6_000.0, cpus=32, memory="384G"
    )
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(dispatcher, "CAPACITY_LOCK_PATH", path)

    capacity = dispatcher._capacity_lock(tmp_path, configs)

    assert capacity["fit_count"] == 24
    assert capacity["transitions_total"] == 77_070_336
    assert capacity["workers_total"] == 16
    assert capacity["workers_per_arm"] == 4
    assert capacity["workers_per_gpu"] == 8
    assert capacity["minimum_cpus"] == 32
    assert capacity["minimum_memory_bytes"] == 384 * 1024**3


def test_manager_requires_the_h05_measured_cpu_and_memory_envelope() -> None:
    capacity = {"minimum_cpus": 40, "minimum_memory_bytes": 512 * 1024**3}
    resources = {
        "cpu_ids": list(range(96)),
        "memory_limit_bytes": 512 * 1024**3,
    }

    assert dispatcher._validate_h07_resource_envelope(resources, capacity) == list(range(96))
    with pytest.raises(RuntimeError, match="requires at least 40 allocated CPUs"):
        dispatcher._validate_h07_resource_envelope(
            {**resources, "cpu_ids": list(range(32))}, capacity
        )
    with pytest.raises(RuntimeError, match="requires at least 549755813888 bytes"):
        dispatcher._validate_h07_resource_envelope(
            {**resources, "memory_limit_bytes": 128 * 1024**3}, capacity
        )
    with pytest.raises(RuntimeError, match="exposes unavailable"):
        dispatcher._validate_h07_resource_envelope(
            {**resources, "memory_limit_bytes": None}, capacity
        )


def test_final_admission_allows_approved_h06_skip_but_requires_checkpoint_parity() -> None:
    assert dispatcher.FINAL_ADMISSION_GATES["h06_diagnostics"] == (
        "PASS_DIAGNOSTIC_ONLY_FIXED_CONTROL",
        "SKIPPED_FIXED_CONTROL_PREAPPROVED",
    )
    assert dispatcher.FINAL_ADMISSION_GATES["cuda_checkpoint_parity"] == "PASS"


def test_manager_preflight_checks_topology_without_starting_mps_or_trainers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = "1" * 40
    run_dir = tmp_path / "campaign"
    run_dir.mkdir()
    (run_dir / "campaign.json").write_text(
        json.dumps(
            {
                "campaign_id": "preflight-test",
                "source_commit": commit,
                "capacity_lock": {
                    "minimum_cpus": 96,
                    "minimum_memory_bytes": 512 * 1024**3,
                },
                "worker_limits": {
                    "workers_total": 24,
                    "workers_per_arm": 6,
                    "workers_per_gpu": 12,
                    "gpus_total": 2,
                },
            }
        )
    )
    monkeypatch.setattr(
        dispatcher,
        "_source_identity",
        lambda _root: {"commit": commit, "dirty": False, "dirty_files": []},
    )
    monkeypatch.setattr(dispatcher, "_slurm_layout", lambda rank, _limits: (24, 6, 12))
    monkeypatch.setattr(
        dispatcher,
        "available_resources",
        lambda: {
            "cpu_ids": list(range(96)),
            "memory_limit_bytes": 512 * 1024**3,
        },
    )
    monkeypatch.setattr(
        dispatcher,
        "gpu_memory_inventory",
        lambda: [
            {
                "uuid": "GPU-a",
                "name": "NVIDIA GH200 480GB",
                "free_bytes": 80 * 1024**3,
            },
            {
                "uuid": "GPU-b",
                "name": "NVIDIA GH200 480GB",
                "free_bytes": 80 * 1024**3,
            },
        ],
    )
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setattr(
        system_subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("preflight must not start MPS"),
    )
    monkeypatch.setattr(
        system_subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("preflight must not start trainers"),
    )

    assert dispatcher.run_node_manager(run_dir, 0, preflight_only=True) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "H07_MANAGER_PREFLIGHT_PASS"
    assert result["training_workers"] == 24
    assert result["allocated_cpus"] == 96
    assert result["memory_limit_bytes"] == 512 * 1024**3
    assert result["trainer_processes_started"] == 0
    assert result["mps_started"] is False
    assert list(run_dir.iterdir()) == [run_dir / "campaign.json"]


def test_manager_refuses_dispatch_without_final_admission_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = "2" * 40
    run_dir = tmp_path / "campaign"
    run_dir.mkdir()
    (run_dir / "campaign.json").write_text(
        json.dumps(
            {
                "campaign_id": "admission-required-test",
                "source_commit": commit,
                "capacity_lock": {
                    "minimum_cpus": 96,
                    "minimum_memory_bytes": 512 * 1024**3,
                },
                "worker_limits": {
                    "workers_total": 24,
                    "workers_per_arm": 6,
                    "workers_per_gpu": 12,
                    "gpus_total": 2,
                },
            }
        )
    )
    _clean_source(monkeypatch, commit)
    monkeypatch.setattr(dispatcher, "_slurm_layout", lambda rank, _limits: (24, 6, 12))
    monkeypatch.setattr(
        dispatcher,
        "available_resources",
        lambda: {
            "cpu_ids": list(range(96)),
            "memory_limit_bytes": 512 * 1024**3,
        },
    )
    monkeypatch.setattr(
        dispatcher,
        "gpu_memory_inventory",
        lambda: [
            {"uuid": "GPU-a", "name": "NVIDIA GH200", "free_bytes": 80 * 1024**3},
            {"uuid": "GPU-b", "name": "NVIDIA GH200", "free_bytes": 80 * 1024**3},
        ],
    )
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setattr(
        system_subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("manager must reject admission before starting MPS"),
    )
    monkeypatch.setattr(
        system_subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail(
            "manager must reject admission before starting trainers"
        ),
    )

    with pytest.raises(RuntimeError, match="final admission receipt"):
        dispatcher.run_node_manager(run_dir, 0)

    assert list(run_dir.iterdir()) == [run_dir / "campaign.json"]


def test_resolved_config_snapshot_normalizes_runtime_effective_env_count(tmp_path: Path) -> None:
    output = tmp_path / "seed42"
    output.mkdir()
    snapshot_path = output / "config.yaml"
    snapshot_path.write_text(
        "quality_execution:\n"
        "  requested_n_envs: 16\n"
        "  effective_n_envs: 16\n"
        "  exact_n_envs: true\n",
        encoding="utf-8",
    )
    manifest_config = {
        "path": str(snapshot_path),
        "sha256": dispatcher._sha256(snapshot_path),
    }
    unit = {
        "resolved_config_sha256": "0d8476b1318dd1749c552986c805f1e4bb5e832ac7187d9f02aa077d37c40c16"
    }

    assert dispatcher._validate_resolved_config_snapshot(output, manifest_config, unit) == (
        True,
        "resolved config snapshot verified",
    )


def _plan2_fit_identity(*, phase: str, fold: int | None, budget: int = 500) -> dict[str, object]:
    return {
        "campaign_id": "plan2-h07-20261203",
        "arm": "q0_control",
        "source_commit": "a" * 40,
        "config_sha256": "b" * 64,
        "data_manifest_sha256": "c" * 64,
        "phase": phase,
        "seed": 42,
        "fold": fold,
        "requested_transitions": budget,
    }


def _resolved_config_sha256(steps: int = 500) -> str:
    return dispatcher._canonical_sha256(
        {
            "ppo": {"total_timesteps": steps},
            "quality_execution": {
                "requested_n_envs": 16,
                "effective_n_envs": None,
                "exact_n_envs": True,
            },
        }
    )


def _plan2_seed_manifest(identity: dict[str, Any], checkpoint: Path) -> dict[str, object]:
    config_path = checkpoint.parent.parent / "config.yaml"
    config_path.write_text(
        json.dumps(
            {
                "ppo": {"total_timesteps": identity["requested_transitions"]},
                "quality_execution": {
                    "requested_n_envs": 16,
                    "exact_n_envs": True,
                    "effective_n_envs": 16,
                },
            }
        )
    )
    return {
        "artifact_paths": {"checkpoint": str(checkpoint.relative_to(checkpoint.parent.parent))},
        "checkpoint": {"sha256": dispatcher._sha256(checkpoint)},
        "seed": 42,
        "completed_steps": int(identity["requested_transitions"]),
        "source": {"available": True, "head": identity["source_commit"], "dirty_files": []},
        "config": {"path": str(config_path.resolve()), "sha256": dispatcher._sha256(config_path)},
        "training_protocol": {"plan2_campaign_identity": identity},
    }


def test_seed_output_must_match_registered_campaign_arm_config_and_data_identity(
    tmp_path: Path,
) -> None:
    identity = _plan2_fit_identity(phase="train_seed", fold=None)
    output = tmp_path / "arms/q0_control/seeds/seed42"
    checkpoint = output / "model/policy.zip"
    checkpoint.parent.mkdir(parents=True)
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "valid")
    output.mkdir(parents=True, exist_ok=True)
    manifest = _plan2_seed_manifest(identity, checkpoint)
    manifest["artifact_paths"] = {"checkpoint": "model/policy.zip"}
    (output / "run_manifest.json").write_text(json.dumps(manifest))
    (output / "train_equity_gate.json").write_text("{}")
    (output / "train_path_outcome.json").write_text("{}")
    campaign = {
        "campaign_id": identity["campaign_id"],
        "source_commit": identity["source_commit"],
        "arm_identities": {
            "q0_control": {
                "config_sha256": identity["config_sha256"],
                "resolved_config_sha256": _resolved_config_sha256(),
                "manifest_sha256": identity["data_manifest_sha256"],
            }
        },
    }
    unit = {
        "output_relpath": "arms/q0_control/seeds/seed42",
        "phase": "train_seed",
        "arm": "q0_control",
        "seed": 42,
        "requested_transitions": 500,
        "config_sha256": identity["config_sha256"],
        "resolved_config_sha256": _resolved_config_sha256(),
        "manifest_sha256": identity["data_manifest_sha256"],
        "checkpoint_identity": identity,
    }

    assert dispatcher._validate_work_output(tmp_path, campaign, unit)[0] is True

    snapshot_path = output / "config.yaml"
    snapshot_path.write_text(
        '{"ppo":{"total_timesteps":501},"quality_execution":'
        '{"requested_n_envs":16,"exact_n_envs":true,"effective_n_envs":16}}'
    )
    valid, reason = dispatcher._validate_work_output(tmp_path, campaign, unit)
    assert valid is False
    assert "resolved config" in reason or "config snapshot" in reason
    snapshot_path.write_text(
        '{"ppo":{"total_timesteps":500},"quality_execution":'
        '{"requested_n_envs":16,"exact_n_envs":true,"effective_n_envs":16}}'
    )
    manifest_config = manifest["config"]
    assert isinstance(manifest_config, dict)
    manifest_config["sha256"] = dispatcher._sha256(snapshot_path)

    for field in ("campaign_id", "arm", "config_sha256", "data_manifest_sha256"):
        mutated = json.loads(json.dumps(manifest))
        mutated["training_protocol"]["plan2_campaign_identity"][field] = "wrong"
        (output / "run_manifest.json").write_text(json.dumps(mutated))
        valid, reason = dispatcher._validate_work_output(tmp_path, campaign, unit)
        assert valid is False, field
        assert "registered" in reason or "identity" in reason

    mismatched_campaign = json.loads(json.dumps(campaign))
    mismatched_campaign["arm_identities"]["q0_control"]["manifest_sha256"] = "f" * 64
    (output / "run_manifest.json").write_text(json.dumps(manifest))
    valid, reason = dispatcher._validate_work_output(tmp_path, mismatched_campaign, unit)
    assert valid is False
    assert "campaign" in reason or "registered" in reason


def test_fold_output_must_bind_the_registered_seed_manifest_and_fit_identity(
    tmp_path: Path,
) -> None:
    seed_identity = _plan2_fit_identity(phase="train_seed", fold=None)
    seed_root = tmp_path / "arms/q0_control/seeds/seed42"
    checkpoint = seed_root / "model/policy.zip"
    checkpoint.parent.mkdir(parents=True)
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "valid")
    seed_manifest = _plan2_seed_manifest(seed_identity, checkpoint)
    seed_manifest["artifact_paths"] = {"checkpoint": "model/policy.zip"}
    seed_manifest_path = seed_root / "run_manifest.json"
    seed_manifest_path.write_text(json.dumps(seed_manifest))
    run_manifest_sha = dispatcher._sha256(seed_manifest_path)
    wf_identity = {
        "schema_version": "walk-forward-progress-v1",
        "seed": 42,
        "run_manifest_sha256": run_manifest_sha,
        "wf_splits": 5,
        "purge_bars": 60,
        "embargo_bars": 20,
        "wf_steps": 500,
    }
    receipt = {
        "schema_version": "walk-forward-fold-receipt-v1",
        "identity": wf_identity,
        "record": {
            "fold": 2,
            "split_sha256": "d" * 64,
            "fold_identity_sha256": fold_identity_sha256(wf_identity, 2, "d" * 64),
        },
    }
    receipt_path = tmp_path / "fold_2.json"
    receipt_path.write_text(json.dumps(receipt))
    campaign = {
        "campaign_id": seed_identity["campaign_id"],
        "source_commit": seed_identity["source_commit"],
        "created_root": str(tmp_path),
        "arm_identities": {
            "q0_control": {
                "config_sha256": seed_identity["config_sha256"],
                "resolved_config_sha256": _resolved_config_sha256(),
                "manifest_sha256": seed_identity["data_manifest_sha256"],
            }
        },
        "walk_forward": {"splits": 5, "purge_bars": 60, "embargo_bars": 20},
    }
    unit = {
        "output_relpath": "fold_2.json",
        "campaign_dir_relpath": "arms/q0_control",
        "phase": "walk_forward_fold",
        "arm": "q0_control",
        "seed": 42,
        "fold": 2,
        "requested_transitions": 500,
        "config_sha256": seed_identity["config_sha256"],
        "resolved_config_sha256": _resolved_config_sha256(),
        "manifest_sha256": seed_identity["data_manifest_sha256"],
        "checkpoint_identity": _plan2_fit_identity(phase="walk_forward_fold", fold=2),
    }

    assert dispatcher._validate_work_output(tmp_path, campaign, unit)[0] is True

    for field in ("run_manifest_sha256", "seed", "wf_splits", "wf_steps"):
        mutated = json.loads(json.dumps(receipt))
        mutated["identity"][field] = "wrong"
        receipt_path.write_text(json.dumps(mutated))
        valid, _reason = dispatcher._validate_work_output(tmp_path, campaign, unit)
        assert valid is False, field


def test_finalizer_preserves_a_valid_negative_survival_gate(tmp_path: Path) -> None:
    arm_identity = {
        "config_sha256": "b" * 64,
        "resolved_config_sha256": "e" * 64,
        "manifest_sha256": "c" * 64,
    }
    campaign = {
        "campaign_id": "plan2-h07-20261203",
        "source_commit": "a" * 40,
        "seeds": [42, 43, 44, 45, 46, 47],
        "walk_forward": {"splits": 5},
        "arm_identities": {"q0_control": arm_identity},
    }
    unit = {
        "arm": "q0_control",
        "config_sha256": arm_identity["config_sha256"],
        "resolved_config_sha256": arm_identity["resolved_config_sha256"],
        "manifest_sha256": arm_identity["manifest_sha256"],
        "phase": "finalize",
        "output_relpath": "arms/q0_control/survival_phase_gate.json",
    }
    gate_path = tmp_path / unit["output_relpath"]
    gate_path.parent.mkdir(parents=True)
    gate = {
        "schema_version": 1,
        "status": "fail",
        "seeds": campaign["seeds"],
        "walk_forward_splits": 5,
        "failures": ["seed 42: train equity evidence reports a hard-risk failure"],
        "evidence": [],
    }
    gate_path.write_text(json.dumps(gate))

    valid, reason = dispatcher._validate_work_output(tmp_path, campaign, unit)

    assert valid is True
    assert "negative" in reason

    gate["status"] = "unexpected"
    gate_path.write_text(json.dumps(gate))
    assert dispatcher._validate_work_output(tmp_path, campaign, unit)[0] is False


@pytest.mark.parametrize(
    "gpus",
    [
        [
            {"uuid": "GPU-a", "name": "NVIDIA GH200 480GB", "free_bytes": 80 * 1024**3},
            {"uuid": "GPU-a", "name": "NVIDIA GH200 480GB", "free_bytes": 80 * 1024**3},
        ],
        [
            {"uuid": "GPU-a", "name": "NVIDIA GH200 480GB", "free_bytes": 80 * 1024**3},
            {"uuid": "GPU-b", "name": "NVIDIA H100 80GB", "free_bytes": 80 * 1024**3},
        ],
    ],
    ids=["duplicate-device", "wrong-gpu-model"],
)
def test_h07_gpu_validation_rejects_duplicate_or_non_gh200_devices(
    gpus: list[dict[str, object]],
) -> None:
    with pytest.raises(RuntimeError):
        dispatcher._validate_h07_gpu_inventory(gpus)


@pytest.mark.parametrize(
    ("time_left", "expected_seconds"),
    [("47:48", 2_868), ("03:47:48", 13_668), ("1-03:47:48", 100_068)],
)
def test_remaining_allocation_time_uses_scheduler_time_left(
    monkeypatch: pytest.MonkeyPatch, time_left: str, expected_seconds: int
) -> None:
    monkeypatch.setattr(
        system_subprocess,
        "check_output",
        lambda *_args, **_kwargs: time_left,
    )

    assert dispatcher._remaining_allocation_seconds("12345") == expected_seconds


def test_claims_seed_before_folds_and_respects_arm_slots(tmp_path: Path) -> None:
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "f" * 40,
        "work_units": [
            {
                "unit_id": "seed-a-42",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "train_seed",
                "seed": 42,
                "fold": None,
                "requested_transitions": 3_211_264,
                "depends_on": [],
            },
            {
                "unit_id": "fold-a-42-0",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "walk_forward_fold",
                "seed": 42,
                "fold": 0,
                "depends_on": ["seed-a-42"],
            },
        ],
    }
    run_dir = tmp_path / "campaign"
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    dispatcher.initialize_campaign(run_dir, plan)

    assert dispatcher.claim_next_work(run_dir, "local", {"q0_control": 0}) is None
    seed = dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1})
    assert seed is not None and seed["unit_id"] == "seed-a-42"
    assert dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1}) is None

    dispatcher.record_attempt(
        run_dir,
        seed["unit_id"],
        {"attempt_id": seed["attempt_id"], "status": "completed", "validated": True},
    )
    fold = dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1})
    assert fold is not None and fold["unit_id"] == "fold-a-42-0"


def test_interrupted_attempt_archives_partial_artifacts_and_restarts_from_seed(
    tmp_path: Path,
) -> None:
    checkpoint_identity = {
        "source_commit": "1" * 40,
        "config_sha256": "2" * 64,
        "phase": "train_seed",
        "seed": 42,
        "fold": None,
        "requested_transitions": 3_211_264,
    }
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "1" * 40,
        "created_root": str(tmp_path),
        "work_units": [
            {
                "unit_id": "seed-a-42",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "train_seed",
                "seed": 42,
                "fold": None,
                "depends_on": [],
                "requested_transitions": 3_211_264,
                "checkpoint_dir_relpath": "arms/q0_control/seeds/seed42/model",
                "output_relpath": "arms/q0_control/seeds/seed42",
                "checkpoint_identity": checkpoint_identity,
            }
        ],
    }
    run_dir = tmp_path / "campaign"
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    dispatcher.initialize_campaign(run_dir, plan)
    unit = dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1}, job_id="old-job")
    assert unit is not None
    dispatcher.record_attempt(
        run_dir,
        unit["unit_id"],
        {"attempt_id": unit["attempt_id"], "status": "interrupted", "checkpoint": None},
    )

    seed_output = tmp_path / "arms/q0_control/seeds/seed42"
    checkpoint_dir = seed_output / "model"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "ppo_ckpt_250000_steps.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("checkpoint_payload", "weights")
    write_checkpoint_receipt(checkpoint, identity=checkpoint_identity, num_timesteps=250_000)
    (seed_output / "partial.log").write_text("interrupted attempt")

    disposition = dispatcher.record_retry_disposition(run_dir, unit, "allocation ended")

    assert disposition["status"] == "pending"
    assert disposition["retry_mode"] == "fresh_from_seed_after_verified_timeout"
    assert disposition["resume_checkpoint"] is None
    assert len(disposition["archived_artifacts"]) == 1
    archived_output = Path(disposition["archived_artifacts"][0]["archive_path"])
    assert (archived_output / "partial.log").read_text() == "interrupted attempt"
    assert not seed_output.exists()
    assert (run_dir / "attempts/seed-a-42/attempt-0001.json").is_file()
    state = json.loads((run_dir / "work_units/seed-a-42.json").read_text())
    assert state["status"] == "pending"
    assert state["attempt_count"] == 1
    retried = dispatcher.claim_next_work(run_dir, "next-allocation", {"q0_control": 1})
    assert retried is not None
    assert "resume_checkpoint" not in retried
    assert retried["retry_disposition"]["retry_mode"] == "fresh_from_seed_after_verified_timeout"


def test_interrupted_fold_archive_preserves_completed_seed_artifacts(tmp_path: Path) -> None:
    seed_root = tmp_path / "arms/q0_control/seeds/seed42"
    seed_manifest = seed_root / "run_manifest.json"
    seed_manifest.parent.mkdir(parents=True)
    seed_manifest.write_text("completed seed")
    fold_output = seed_root / "walk_forward_folds/fold_0.json"
    fold_output.parent.mkdir(parents=True)
    fold_output.write_text("partial fold")
    checkpoint_dir = seed_root / "walk_forward_checkpoints/fold_0"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "partial.ckpt").write_text("partial checkpoint")
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "1" * 40,
        "created_root": str(tmp_path),
        "work_units": [
            {
                "unit_id": "fold-a-42-0",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "walk_forward_fold",
                "seed": 42,
                "fold": 0,
                "depends_on": [],
                "requested_transitions": 3_211_264,
                "output_relpath": "arms/q0_control/seeds/seed42/walk_forward_folds/fold_0.json",
                "checkpoint_dir_relpath": (
                    "arms/q0_control/seeds/seed42/walk_forward_checkpoints/fold_0"
                ),
                "checkpoint_identity": {"fit": "registered"},
            }
        ],
    }
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    run_dir = tmp_path / "dispatcher"
    dispatcher.initialize_campaign(run_dir, plan)
    claimed = dispatcher.claim_next_work(
        run_dir,
        "local",
        {"q0_control": 1},
    )
    assert claimed is not None
    dispatcher.record_attempt(
        run_dir,
        claimed["unit_id"],
        {"attempt_id": claimed["attempt_id"], "status": "interrupted", "validated": False},
    )

    disposition = dispatcher.record_retry_disposition(run_dir, claimed, "allocation ended")

    assert len(disposition["archived_artifacts"]) == 2
    assert seed_manifest.read_text() == "completed seed"
    assert not fold_output.exists()
    assert not checkpoint_dir.exists()
    for artifact in disposition["archived_artifacts"]:
        assert Path(artifact["archive_path"]).exists()


def test_stale_claim_recovers_only_after_old_slurm_job_is_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_identity = {
        "source_commit": "1" * 40,
        "config_sha256": "2" * 64,
        "phase": "train_seed",
        "seed": 42,
        "fold": None,
        "requested_transitions": 3_211_264,
    }
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "1" * 40,
        "created_root": str(tmp_path),
        "work_units": [
            {
                "unit_id": "seed-a-42",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "train_seed",
                "seed": 42,
                "fold": None,
                "requested_transitions": 3_211_264,
                "depends_on": [],
                "checkpoint_dir_relpath": "checkpoint-store/seed42",
                "checkpoint_identity": checkpoint_identity,
            }
        ],
    }
    run_dir = tmp_path / "campaign"
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    dispatcher.initialize_campaign(run_dir, plan)
    claimed = dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1}, job_id="old-job")
    assert claimed is not None

    checkpoint_dir = tmp_path / "checkpoint-store/seed42"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "ppo_ckpt_250000_steps.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("checkpoint_payload", "weights")
    write_checkpoint_receipt(checkpoint, identity=checkpoint_identity, num_timesteps=250_000)
    monkeypatch.setattr(dispatcher, "_slurm_job_is_allocation_timeout", lambda _job_id: True)

    recovered = dispatcher.recover_interrupted_claims(run_dir, current_job_id="new-job")

    assert recovered == ["seed-a-42"]
    state = json.loads((run_dir / "work_units/seed-a-42.json").read_text())
    assert state["status"] == "pending"
    assert state["attempts"][0]["attempt_id"] == "attempt-0001"
    retry = dispatcher.claim_next_work(run_dir, "new-node", {"q0_control": 1}, job_id="new-job")
    assert retry is not None
    assert "resume_checkpoint" not in retry
    assert retry["retry_disposition"]["retry_mode"] == "fresh_from_seed_after_verified_timeout"


def test_timeout_recovery_keeps_a_fit_that_completed_before_allocation_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "1" * 40,
        "created_root": str(tmp_path),
        "work_units": [
            {
                "unit_id": "seed-a-42",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "train_seed",
                "seed": 42,
                "fold": None,
                "depends_on": [],
                "requested_transitions": 3_211_264,
                "output_relpath": "arms/q0_control/seeds/seed42",
                "checkpoint_dir_relpath": "arms/q0_control/seeds/seed42/model",
            }
        ],
    }
    run_dir = tmp_path / "dispatcher"
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    dispatcher.initialize_campaign(run_dir, plan)
    dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1}, job_id="old-job")
    monkeypatch.setattr(dispatcher, "_slurm_job_is_allocation_timeout", lambda _job_id: True)
    monkeypatch.setattr(
        dispatcher,
        "_validate_work_output",
        lambda *_args: (True, "complete fit artifacts validated"),
    )

    recovered = dispatcher.recover_interrupted_claims(run_dir, current_job_id="new-job")

    state = json.loads((run_dir / "work_units/seed-a-42.json").read_text())
    assert recovered == ["seed-a-42"]
    assert state["status"] == "completed"
    assert state["attempts"][0]["status"] == "completed"
    assert not (tmp_path / "attempt_archive").exists()


def test_stale_claim_is_preserved_when_prior_job_did_not_time_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = {
        "schema_version": dispatcher.PLAN_SCHEMA_VERSION,
        "campaign_id": "unit-test",
        "source_commit": "1" * 40,
        "created_root": str(tmp_path),
        "work_units": [
            {
                "unit_id": "seed-a-42",
                "kind": "fit",
                "arm": "q0_control",
                "phase": "train_seed",
                "seed": 42,
                "fold": None,
                "requested_transitions": 3_211_264,
                "depends_on": [],
                "checkpoint_dir_relpath": "checkpoint-store/seed42",
                "checkpoint_identity": {
                    "source_commit": "1" * 40,
                    "config_sha256": "2" * 64,
                    "phase": "train_seed",
                    "seed": 42,
                    "fold": None,
                    "requested_transitions": 3_211_264,
                },
            }
        ],
    }
    run_dir = tmp_path / "campaign"
    plan["plan_sha256"] = dispatcher._canonical_sha256(plan)
    dispatcher.initialize_campaign(run_dir, plan)
    dispatcher.claim_next_work(run_dir, "local", {"q0_control": 1}, job_id="old-job")
    monkeypatch.setattr(dispatcher, "_slurm_job_is_allocation_timeout", lambda _job_id: False)

    with pytest.raises(RuntimeError, match="did not end at its time limit"):
        dispatcher.recover_interrupted_claims(run_dir, current_job_id="new-job")

    state = json.loads((run_dir / "work_units/seed-a-42.json").read_text())
    assert state["status"] == "claimed"
    assert state["attempts"] == []


def test_manager_topology_matches_h05_validated_one_node_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    worker_limits = {
        "workers_total": 24,
        "workers_per_arm": 6,
        "workers_per_gpu": 12,
        "gpus_total": 2,
    }
    assert dispatcher._slurm_layout(0, worker_limits) == (24, 6, 12)
    assert dispatcher._slurm_layout(
        0,
        {
            "workers_total": 16,
            "workers_per_arm": 4,
            "workers_per_gpu": 8,
            "gpus_total": 2,
        },
    ) == (16, 4, 8)

    with pytest.raises(RuntimeError, match="registered campaign worker layout"):
        dispatcher._slurm_layout(1, worker_limits)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="registered campaign worker layout"):
        dispatcher._slurm_layout(0, worker_limits)
