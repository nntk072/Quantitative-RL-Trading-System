from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import pytest
from stable_baselines3.common.base_class import BaseAlgorithm

from learning.rl.callbacks import PeriodicCheckpointCallback
from training.artifacts import checkpoint_resume
from training.runner import training


class _CheckpointModel:
    num_timesteps = 250_000
    device = "cpu"

    def __init__(self) -> None:
        self._last_obs = {"x": [1.0]}
        self._last_episode_starts = [False]
        self.env = _CheckpointVecEnv()

    def get_env(self) -> _CheckpointVecEnv:
        return self.env

    def save(self, path: str | Path, *, exclude: list[str] | None = None) -> None:
        del exclude
        destination = Path(f"{path}.zip")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w") as archive:
            archive.writestr("checkpoint_payload", "weights")


class _CheckpointEnv:
    def checkpoint_state(self) -> dict[str, int]:
        return {"value": 0}


class _CheckpointVecEnv:
    num_envs = 1

    def __init__(self) -> None:
        self.envs = [_CheckpointEnv()]

    def env_method(self, method_name: str, *, indices: int) -> list[dict[str, int]]:
        return [getattr(self.envs[indices], method_name)()]


def _write_resumable_receipt(checkpoint: Path, identity: dict[str, object]) -> dict[str, object]:
    runtime = Path(f"{checkpoint}.runtime")
    runtime.write_bytes(b"runtime-state")
    runtime_digest = hashlib.sha256(runtime.read_bytes()).hexdigest()
    return checkpoint_resume.write_checkpoint_receipt(
        checkpoint,
        identity=identity,
        num_timesteps=250_000,
        training_runtime_sha256=runtime_digest,
    )


def test_periodic_checkpoint_records_identity_and_content_hash(tmp_path: Path) -> None:
    identity = {"campaign_sha256": "a" * 64, "phase": "walk_forward_fold", "fold": 2}
    callback = PeriodicCheckpointCallback(
        save_freq=250_000,
        save_path=tmp_path,
        checkpoint_identity=identity,
        verbose=0,
    )
    callback.init_callback(cast(BaseAlgorithm, _CheckpointModel()))
    callback.num_timesteps = 250_000

    callback._save()

    checkpoint = tmp_path / "ppo_ckpt_250000_steps.zip"
    receipt = json.loads(Path(f"{checkpoint}.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert receipt == {
        "schema_version": "training-checkpoint-receipt-v2",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "num_timesteps": 250_000,
        "identity": identity,
        "training_runtime": f"{checkpoint.name}.runtime",
        "training_runtime_sha256": hashlib.sha256(
            Path(f"{checkpoint}.runtime").read_bytes()
        ).hexdigest(),
    }


def test_resume_picker_uses_latest_valid_matching_checkpoint(tmp_path: Path) -> None:
    identity = {"campaign_sha256": "b" * 64, "phase": "train_seed", "seed": 42}
    valid = tmp_path / "ppo_ckpt_250000_steps.zip"
    with ZipFile(valid, "w") as archive:
        archive.writestr("checkpoint_payload", "valid")
    _write_resumable_receipt(valid, identity)

    wrong_identity = tmp_path / "ppo_ckpt_500000_steps.zip"
    with ZipFile(wrong_identity, "w") as archive:
        archive.writestr("checkpoint_payload", "wrong run")
    _write_resumable_receipt(wrong_identity, {"campaign_sha256": "c" * 64})
    corrupt = tmp_path / "ppo_ckpt_750000_steps.zip"
    corrupt.write_bytes(b"not a zip")

    selected = checkpoint_resume.select_latest_verified_checkpoint(
        tmp_path, expected_identity=identity, maximum_timesteps=3_211_264
    )

    assert selected == valid


def test_resume_picker_returns_none_when_no_valid_checkpoint_exists(tmp_path: Path) -> None:
    (tmp_path / "ppo_latest.zip").write_bytes(b"truncated archive")

    selected = checkpoint_resume.select_latest_verified_checkpoint(
        tmp_path,
        expected_identity={"campaign_sha256": "d" * 64, "phase": "train_seed", "seed": 42},
        maximum_timesteps=3_211_264,
    )

    assert selected is None


def test_checkpoint_identity_binds_source_config_phase_seed_and_budget() -> None:
    identity = checkpoint_resume.build_checkpoint_identity(
        campaign_id="plan2-h07-20261203",
        arm="representation_b",
        source_commit="1" * 40,
        config_sha256="2" * 64,
        data_manifest_sha256="3" * 64,
        phase="walk_forward_fold",
        seed=44,
        fold=3,
        requested_transitions=3_211_264,
    )

    assert identity == {
        "campaign_id": "plan2-h07-20261203",
        "arm": "representation_b",
        "source_commit": "1" * 40,
        "config_sha256": "2" * 64,
        "data_manifest_sha256": "3" * 64,
        "phase": "walk_forward_fold",
        "seed": 44,
        "fold": 3,
        "requested_transitions": 3_211_264,
    }


def test_campaign_preflight_selects_verified_seed_checkpoint_before_data_prep(
    tmp_path: Path,
) -> None:
    config = Path("config/research/survival_trade_setup_mtf_control.yaml").resolve()
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    campaign_dir = tmp_path / "plan2-h07-20261203" / "arms" / "q0_control"
    args = type(
        "CampaignArgs",
        (),
        {
            "survival_campaign_phase": "train_seed",
            "survival_campaign_dir": str(campaign_dir),
            "survival_campaign_seed": 42,
            "expected_source_commit": "e" * 40,
            "expected_config_sha256": config_hash,
            "expected_data_manifest_sha256": "f" * 64,
            "survival_campaign_id": "plan2-h07-20261203",
            "confirmatory_arm": "q0_control",
            "config": str(config),
            "wf_steps": None,
            "resume_checkpoint": None,
        },
    )()
    checkpoint_dir = campaign_dir / "seeds/seed42/model"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "ppo_ckpt_250000_steps.zip"
    identity = {
        "campaign_id": "plan2-h07-20261203",
        "arm": "q0_control",
        "source_commit": "e" * 40,
        "config_sha256": config_hash,
        "data_manifest_sha256": "f" * 64,
        "phase": "train_seed",
        "seed": 42,
        "fold": None,
        "requested_transitions": 3_211_264,
    }
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("checkpoint_payload", "weights")
    _write_resumable_receipt(checkpoint, identity)

    training._preflight_campaign_checkpoint(args)

    assert args.resume_checkpoint == str(checkpoint.resolve())


def test_campaign_preflight_refuses_invalid_checkpoint_before_data_prep(tmp_path: Path) -> None:
    config = Path("config/research/survival_trade_setup_mtf_control.yaml").resolve()
    args = type(
        "CampaignArgs",
        (),
        {
            "survival_campaign_phase": "train_seed",
            "survival_campaign_dir": str(tmp_path / "plan2-h07-20261203" / "arms" / "q0_control"),
            "survival_campaign_id": "plan2-h07-20261203",
            "confirmatory_arm": "q0_control",
            "survival_campaign_seed": 42,
            "expected_source_commit": "e" * 40,
            "expected_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "expected_data_manifest_sha256": "f" * 64,
            "config": str(config),
            "wf_steps": None,
            "resume_checkpoint": None,
        },
    )()
    checkpoint_dir = tmp_path / "plan2-h07-20261203/arms/q0_control/seeds/seed42/model"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "ppo_latest.zip").write_bytes(b"corrupt checkpoint")

    with pytest.raises(SystemExit, match="refusing to restart"):
        training._preflight_campaign_checkpoint(args)
