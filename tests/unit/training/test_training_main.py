from __future__ import annotations

import hashlib
import json
import runpy
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from omegaconf import OmegaConf

import training.runner.training as training
from artifacts.checkpoint_resume import build_checkpoint_identity, write_checkpoint_receipt


def _campaign_setup(tmp_path: Path, args: Namespace) -> SimpleNamespace:
    run_dir = Path(args.survival_campaign_dir)
    cfg = OmegaConf.create({"env": {"reward_mode": "survival"}, "ppo": {"total_timesteps": 100}})
    config = SimpleNamespace(cfg=cfg, args=args, device="cpu")
    data = SimpleNamespace(
        feat_cache=tmp_path / "features.parquet",
        feature_cache_hash="fixture-hash",
        feature_cache_mode="read_write",
        feature_cache_materialized=True,
        feature_columns=["close"],
        train_bars=None,
        train_sec=None,
        cache_dir=tmp_path,
        primary_sym="ES",
        primary_ticks=None,
        primary_timeframe_bars=None,
        secondary_timeframe_bars=None,
        futures_identity=None,
        asset_class="non_futures",
        schedule_path=tmp_path / "schedule.csv",
        env_vae=None,
        pre_ny_by_date=None,
        vae_model=None,
    )
    assets = SimpleNamespace(
        is_multi_seed=True,
        run_dir=run_dir,
        train_bar_count=100,
        test_bar_count=50,
        seeds=[42, 43, 44, 45, 46, 47],
    )
    return SimpleNamespace(configuration=config, data=data, run_assets=assets)


def _campaign_args(tmp_path: Path, phase: str) -> Namespace:
    config_path = tmp_path / "survival.yaml"
    config_path.write_text("ppo:\n  total_timesteps: 100\n", encoding="utf-8")
    return Namespace(
        survival_campaign_dir=str(tmp_path / "plan2_test" / "arms" / "q0_control"),
        survival_campaign_id="plan2_test",
        confirmatory_arm="q0_control",
        config=str(config_path),
        expected_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        expected_source_commit="b" * 40,
        expected_data_manifest_sha256="a" * 64,
        survival_campaign_phase=phase,
        survival_campaign_seed=42,
        survival_campaign_fold=2,
        wf_steps=None,
        resume_checkpoint=None,
        seeds=[42, 43, 44, 45, 46, 47],
        seed=42,
        walk_forward=True,
        mvp=False,
    )


@pytest.mark.parametrize("failure_stage", ["seed_training", "finalization", "walk_forward"])
@pytest.mark.parametrize("gate_failure_kind", ["system_exit", "runtime_error"])
def test_failed_survival_qualification_writes_gate_and_stops_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_stage: str,
    gate_failure_kind: str,
) -> None:
    seeds = [42, 43, 44, 45, 46, 47]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = SimpleNamespace(
        cfg=OmegaConf.create({"env": {"reward_mode": "survival"}}),
        args=Namespace(),
    )
    data = SimpleNamespace(
        feat_cache=tmp_path / "features.parquet",
        feature_cache_hash="fixture-hash",
        feature_cache_mode="read_write",
        feature_cache_materialized=True,
        feature_columns=[],
        train_bars=None,
        train_sec=None,
        cache_dir=tmp_path,
        primary_sym="US100.cash",
        primary_ticks=None,
        primary_timeframe_bars=None,
        secondary_timeframe_bars=None,
        futures_identity=None,
        asset_class="non_futures",
        schedule_path=None,
        env_vae=None,
        pre_ny_by_date=None,
        vae_model=None,
    )
    config.device = "cpu"
    assets = SimpleNamespace(
        is_multi_seed=True,
        run_dir=run_dir,
        train_bar_count=10,
        test_bar_count=5,
        seeds=seeds,
    )
    prep = SimpleNamespace(configuration=config, data=data, run_assets=assets)
    seed_results = [{"seed": seed} for seed in seeds]
    gate_attempts: list[dict[str, Any]] = []

    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    def fail_seed_training(_context: Any) -> None:
        raise RuntimeError("SEED_TRAINING_FAILED")

    monkeypatch.setattr(
        training,
        "run_seed_training",
        fail_seed_training
        if failure_stage == "seed_training"
        else lambda _context: (seed_results, 100),
    )

    def fail_training(**_kwargs: Any) -> None:
        raise SystemExit("TRAIN_SURVIVAL_FAILED: seeds=[47]")

    def write_failure_gate(**kwargs: Any) -> None:
        gate_attempts.append(kwargs)
        if gate_failure_kind == "runtime_error":
            raise RuntimeError("gate artifact storage failed")
        gate_path = Path(kwargs["run_dir"]) / "survival_phase_gate.json"
        gate_path.write_text(
            json.dumps({"status": "fail", "failures": ["training survival failed"]}),
            encoding="utf-8",
        )
        raise SystemExit("SURVIVAL_PHASE_GATE_FAILED: training survival failed")

    monkeypatch.setattr(
        training,
        "finalize_training_run",
        fail_training if failure_stage == "finalization" else lambda **_kwargs: None,
    )
    monkeypatch.setattr(training, "build_survival_gate", write_failure_gate)
    walk_forward = Mock()
    if failure_stage == "walk_forward":
        walk_forward.side_effect = RuntimeError("WALK_FORWARD_FAILED")
    monkeypatch.setattr(training, "run_walk_forward_validation", walk_forward)

    expected_error = {
        "seed_training": RuntimeError,
        "finalization": SystemExit,
        "walk_forward": RuntimeError,
    }[failure_stage]
    expected_message = {
        "seed_training": "SEED_TRAINING_FAILED",
        "finalization": "TRAIN_SURVIVAL_FAILED",
        "walk_forward": "WALK_FORWARD_FAILED",
    }[failure_stage]
    with pytest.raises(expected_error, match=expected_message):
        training.main()

    assert len(gate_attempts) == 1
    assert gate_attempts[0]["seeds"] == seeds
    assert gate_attempts[0]["forced_failures"][0].startswith(
        "survival qualification execution failed:"
    )
    assert expected_message in gate_attempts[0]["forced_failures"][0]
    gate_path = run_dir / "survival_phase_gate.json"
    if gate_failure_kind == "system_exit":
        assert json.loads(gate_path.read_text())["status"] == "fail"
    else:
        assert not gate_path.exists()
    if failure_stage == "finalization" or failure_stage == "seed_training":
        walk_forward.assert_not_called()
    else:
        walk_forward.assert_called_once()


def test_train_seed_campaign_resumes_existing_checkpoint_in_selected_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    prep = _campaign_setup(tmp_path, args)
    checkpoint = prep.run_assets.run_dir / "seeds" / "seed42" / "model" / "ppo_latest.zip"
    checkpoint.parent.mkdir(parents=True)
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "valid checkpoint")
    runtime = Path(f"{checkpoint}.runtime")
    runtime.write_bytes(b"valid training runtime state")
    write_checkpoint_receipt(
        checkpoint,
        identity=build_checkpoint_identity(
            campaign_id=args.survival_campaign_id,
            arm=args.confirmatory_arm,
            source_commit=args.expected_source_commit,
            config_sha256=args.expected_config_sha256,
            data_manifest_sha256=args.expected_data_manifest_sha256,
            phase="train_seed",
            seed=42,
            fold=None,
            requested_transitions=100,
        ),
        num_timesteps=50,
        training_runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),
    )
    calls: list[list[int]] = []
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    def run_selected_seeds(_context: Any, *, selected_seeds: list[int]) -> tuple[list[Any], int]:
        calls.append(selected_seeds)
        return [], 100

    monkeypatch.setattr(
        training,
        "run_seed_training",
        run_selected_seeds,
    )

    training.main()

    assert args.resume_checkpoint == str(checkpoint.resolve())
    assert calls == [[42]]


def test_walk_forward_campaign_requires_completed_seed_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "walk_forward_fold")
    prep = _campaign_setup(tmp_path, args)
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "walk_forward_fold"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(training, "run_walk_forward_validation", Mock())

    with pytest.raises(SystemExit, match="must finish training before walk-forward"):
        training.main()


def test_survival_campaign_finalize_validates_and_writes_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "finalize")
    prep = _campaign_setup(tmp_path, args)
    validated: list[Path] = []
    gates: list[list[int]] = []
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "finalize"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training, "_prepare_training_configuration", lambda _args: prep.configuration
    )
    monkeypatch.setattr(
        training,
        "validate_survival_campaign",
        lambda **kwargs: validated.append(kwargs["run_dir"]),
    )
    monkeypatch.setattr(
        training,
        "build_survival_gate",
        lambda **kwargs: gates.append(kwargs["seeds"]),
    )

    training.main()

    assert validated == [Path(args.survival_campaign_dir).resolve()]
    assert gates == [args.seeds]


def test_successful_survival_training_finalizes_gate_and_all_seed_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep = _campaign_setup(tmp_path, _campaign_args(tmp_path, "finalize"))
    results = [{"seed": seed} for seed in prep.run_assets.seeds]
    calls: dict[str, Any] = {"folds": [], "gates": []}
    monkeypatch.setattr(sys, "argv", ["training"])
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(training, "run_seed_training", lambda _context: (results, 100))
    monkeypatch.setattr(training, "finalize_training_run", lambda **_kwargs: None)
    monkeypatch.setattr(
        training,
        "run_walk_forward_validation",
        lambda **kwargs: calls["folds"].append(kwargs["seed"]),
    )
    monkeypatch.setattr(
        training,
        "build_survival_gate",
        lambda **kwargs: calls["gates"].append(kwargs["seeds"]),
    )

    training.main()

    assert calls["folds"] == prep.run_assets.seeds
    assert calls["gates"] == [prep.run_assets.seeds]


def test_successful_portfolio_training_validates_only_the_last_seed_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep = _campaign_setup(tmp_path, _campaign_args(tmp_path, "finalize"))
    prep.configuration.cfg.env.reward_mode = "dsr"
    results = [{"seed": 42}, {"seed": 43}]
    folds: list[int] = []
    gates: list[object] = []
    monkeypatch.setattr(sys, "argv", ["training"])
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(training, "run_seed_training", lambda _context: (results, 100))
    monkeypatch.setattr(training, "finalize_training_run", lambda **_kwargs: None)
    monkeypatch.setattr(
        training,
        "run_walk_forward_validation",
        lambda **kwargs: folds.append(kwargs["seed"]),
    )
    monkeypatch.setattr(training, "build_survival_gate", lambda **kwargs: gates.append(kwargs))

    training.main()

    assert folds == [43]
    assert gates == []


def test_training_module_entrypoint_runs_with_fully_stubbed_training_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.runner import (
        reporting_runtime,
        seed_runtime,
        setup_runtime,
        walk_forward_validation,
    )

    prep = _campaign_setup(tmp_path, _campaign_args(tmp_path, "finalize"))
    prep.configuration.cfg.env.reward_mode = "dsr"
    monkeypatch.setattr(
        setup_runtime,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(seed_runtime, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(seed_runtime, "run_seed_training", lambda _context: ([{"seed": 42}], 10))
    monkeypatch.setattr(reporting_runtime, "finalize_training_run", lambda **_kwargs: None)
    monkeypatch.setattr(
        walk_forward_validation, "run_walk_forward_validation", lambda **_kwargs: None
    )
    monkeypatch.setattr(sys, "argv", ["training"])

    runpy.run_path(str(Path(training.__file__)), run_name="__main__")


def test_checkpoint_preflight_rejects_changed_config_and_foreign_checkpoint(
    tmp_path: Path,
) -> None:
    args = _campaign_args(tmp_path, "train_seed")
    args.expected_config_sha256 = "0" * 64
    with pytest.raises(SystemExit, match="config changed"):
        training._preflight_campaign_checkpoint(args)

    args = _campaign_args(tmp_path, "train_seed")
    args.resume_checkpoint = str(tmp_path / "another-fit" / "model.zip")
    with pytest.raises(SystemExit, match="belongs to a different fit"):
        training._preflight_campaign_checkpoint(args)


def test_checkpoint_preflight_accepts_renamed_campaign_directory(tmp_path: Path) -> None:
    args = _campaign_args(tmp_path, "train_seed")
    args.survival_campaign_dir = str(Path(args.survival_campaign_dir).with_name("renamed_arm"))

    training._preflight_campaign_checkpoint(args)


def test_checkpoint_preflight_refuses_invalid_resume_and_unverified_existing_artifacts(
    tmp_path: Path,
) -> None:
    args = _campaign_args(tmp_path, "train_seed")
    checkpoint_dir = Path(args.survival_campaign_dir) / "seeds/seed42/model"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "ppo_latest.zip"
    checkpoint.write_bytes(b"not a checkpoint")
    args.resume_checkpoint = str(checkpoint)
    with pytest.raises(SystemExit, match="checkpoint is invalid"):
        training._preflight_campaign_checkpoint(args)

    args.resume_checkpoint = None
    with pytest.raises(SystemExit, match="refusing to restart from zero"):
        training._preflight_campaign_checkpoint(args)


def test_completed_seed_verification_requires_checkpoint_and_gate_artifacts(
    tmp_path: Path,
) -> None:
    seed_dir = tmp_path / "seed42"
    seed_dir.mkdir()
    manifest_path = seed_dir / "run_manifest.json"
    manifest = {
        "artifact_paths": {"checkpoint": "model.zip"},
        "checkpoint": {"sha256": "0" * 64},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint is missing or changed"):
        training._verify_completed_campaign_seed(seed_dir)

    checkpoint = seed_dir / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "valid")
    manifest["checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="train_equity_gate.json"):
        training._verify_completed_campaign_seed(seed_dir)
    (seed_dir / "train_equity_gate.json").write_text("{}", encoding="utf-8")
    (seed_dir / "train_path_outcome.json").write_text("{}", encoding="utf-8")

    training._verify_completed_campaign_seed(seed_dir)


def test_campaign_entry_rejects_incomplete_finalization_and_non_survival_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "finalize")
    args.walk_forward = False
    prep = _campaign_setup(tmp_path, args)
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "finalize"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training, "_prepare_training_configuration", lambda _args: prep.configuration
    )
    with pytest.raises(SystemExit, match="complete seed/fold request"):
        training.main()

    args = _campaign_args(tmp_path, "unsupported")
    prep = _campaign_setup(tmp_path, args)
    prep.configuration.cfg.env.reward_mode = "dsr"
    args.walk_forward = False
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    with pytest.raises(SystemExit, match="uncapped survival qualification"):
        training.main()


def test_campaign_entry_rejects_training_seed_outside_registered_seed_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "unsupported")
    prep = _campaign_setup(tmp_path, args)
    prep.run_assets.seeds = [42, 43, 44, 45, 46]
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    with pytest.raises(SystemExit, match="configured unique seed set"):
        training.main()


def test_walk_forward_campaign_dispatches_registered_single_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "walk_forward_fold")
    prep = _campaign_setup(tmp_path, args)
    seed_dir = Path(args.survival_campaign_dir) / "seeds/seed42"
    seed_dir.mkdir(parents=True)
    (seed_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "walk_forward_fold"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(
        training,
        "run_walk_forward_validation",
        lambda **kwargs: calls.append(kwargs),
    )

    training.main()

    assert len(calls) == 1
    assert calls[0]["run_dir"] == seed_dir
    assert calls[0]["seed"] == 42
    assert calls[0]["only_fold"] == 2
    assert calls[0]["resume_checkpoint"] is None


def test_completed_seed_campaign_skips_training_after_validating_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    seed_dir = Path(args.survival_campaign_dir) / "seeds/seed42"
    seed_dir.mkdir(parents=True)
    checkpoint = seed_dir / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "complete")
    (seed_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "artifact_paths": {"checkpoint": "model.zip"},
                "checkpoint": {"sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
            }
        ),
        encoding="utf-8",
    )
    (seed_dir / "train_equity_gate.json").write_text("{}", encoding="utf-8")
    (seed_dir / "train_path_outcome.json").write_text("{}", encoding="utf-8")
    train = Mock()
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "run_seed_training", train)

    training.main()

    train.assert_not_called()


def test_training_selects_latest_verified_checkpoint_when_preflight_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    prep = _campaign_setup(tmp_path, args)
    checkpoint = prep.run_assets.run_dir / "seeds/seed42/model/ppo_latest.zip"
    checkpoint.parent.mkdir(parents=True)
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "valid")
    runtime = Path(f"{checkpoint}.runtime")
    runtime.write_bytes(b"valid runtime")
    identity = build_checkpoint_identity(
        campaign_id=args.survival_campaign_id,
        arm=args.confirmatory_arm,
        source_commit=args.expected_source_commit,
        config_sha256=args.expected_config_sha256,
        data_manifest_sha256=args.expected_data_manifest_sha256,
        phase="train_seed",
        seed=42,
        fold=None,
        requested_transitions=100,
    )
    write_checkpoint_receipt(
        checkpoint,
        identity=identity,
        num_timesteps=50,
        training_runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(training, "run_seed_training", lambda *_a, **_kw: ([], 100))

    training.main()

    assert args.resume_checkpoint == str(checkpoint.resolve())


def test_training_rechecks_completed_seed_after_preparation_before_duplicate_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    prep = _campaign_setup(tmp_path, args)
    seed_dir = prep.run_assets.run_dir / "seeds/seed42"
    verified: list[Path] = []

    def prepare(_args: Namespace | None = None, *, futures_identity: Any = None) -> SimpleNamespace:
        seed_dir.mkdir(parents=True)
        (seed_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
        return prep

    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(training, "prepare_training_run", prepare)
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)
    monkeypatch.setattr(
        training, "_verify_completed_campaign_seed", lambda path: verified.append(path)
    )
    train = Mock()
    monkeypatch.setattr(training, "run_seed_training", train)

    training.main()

    assert verified == [seed_dir]
    train.assert_not_called()


def test_training_rejects_unknown_campaign_phase_after_valid_admission_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "unknown_phase")
    prep = _campaign_setup(tmp_path, args)
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "unknown_phase"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    with pytest.raises(SystemExit, match="unsupported survival campaign phase"):
        training.main()


def test_training_rejects_checkpoint_outside_selected_seed_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    args.resume_checkpoint = str(tmp_path / "another-seed" / "model.zip")
    prep = _campaign_setup(tmp_path, args)
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    with pytest.raises(SystemExit, match="must belong to the selected seed"):
        training.main()


def test_training_refuses_existing_seed_checkpoint_files_without_a_valid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    prep = _campaign_setup(tmp_path, args)
    checkpoint_dir = prep.run_assets.run_dir / "seeds/seed42/model"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "ppo_latest.zip").write_bytes(b"corrupt checkpoint")
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    with pytest.raises(SystemExit, match="refusing to restart the fit from zero"):
        training.main()


def test_training_rejects_resume_checkpoint_without_a_valid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.configuration import cli

    args = _campaign_args(tmp_path, "train_seed")
    prep = _campaign_setup(tmp_path, args)
    checkpoint = prep.run_assets.run_dir / "seeds/seed42/model/ppo_latest.zip"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"not a checkpoint")
    args.resume_checkpoint = str(checkpoint)
    monkeypatch.setattr(sys, "argv", ["training", "--survival-campaign-phase", "train_seed"])
    monkeypatch.setattr(cli, "parse_train_args", lambda: args)
    monkeypatch.setattr(training, "_preflight_campaign_checkpoint", lambda _args: None)
    monkeypatch.setattr(
        training,
        "prepare_training_run",
        lambda _args=None, *, futures_identity=None: prep,
    )
    monkeypatch.setattr(training, "SeedRunContext", lambda preparation: preparation)

    with pytest.raises(SystemExit, match="campaign resume checkpoint is not valid"):
        training.main()


def test_identity_problem_refuses_by_default_and_logs_when_accepted(caplog) -> None:
    with pytest.raises(SystemExit, match="accept_checkpoint_identity_mismatch: true"):
        training._identity_problem(False, "campaign config changed: sha256 aaa -> bbb")

    with caplog.at_level("WARNING"):
        training._identity_problem(True, "campaign config changed: sha256 aaa -> bbb")
    assert "campaign config changed: sha256 aaa -> bbb; proceeding" in caplog.text
