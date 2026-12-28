from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import pytest
from stable_baselines3.common.base_class import BaseAlgorithm

from artifacts import checkpoint_resume
from learning.rl.callbacks import PeriodicCheckpointCallback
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


@pytest.mark.parametrize(
    "updates",
    [
        {"campaign_id": ""},
        {"arm": ""},
        {"data_manifest_sha256": "A" * 64},
        {"data_manifest_sha256": "abc"},
        {"phase": "finalize"},
        {"phase": "train_seed", "fold": 1},
        {"phase": "walk_forward_fold", "fold": None},
        {"requested_transitions": 0},
    ],
)
def test_checkpoint_identity_rejects_incomplete_or_inconsistent_fit_contracts(
    updates: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "campaign_id": "campaign",
        "arm": "control",
        "source_commit": "a" * 40,
        "config_sha256": "b" * 64,
        "data_manifest_sha256": "c" * 64,
        "phase": "train_seed",
        "seed": 42,
        "fold": None,
        "requested_transitions": 500,
    }
    values.update(updates)

    with pytest.raises(ValueError):
        checkpoint_resume.build_checkpoint_identity(**values)  # type: ignore[arg-type]


def test_receipt_writer_rejects_missing_empty_corrupt_and_nonpositive_checkpoints(
    tmp_path: Path,
) -> None:
    identity = {"campaign_id": "campaign"}
    with pytest.raises(FileNotFoundError):
        checkpoint_resume.write_checkpoint_receipt(
            tmp_path / "missing.zip", identity=identity, num_timesteps=1
        )

    empty = tmp_path / "empty.zip"
    with ZipFile(empty, "w"):
        pass
    with pytest.raises(ValueError, match="empty"):
        checkpoint_resume.write_checkpoint_receipt(empty, identity=identity, num_timesteps=1)

    corrupt = tmp_path / "corrupt.zip"
    corrupt.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="unreadable"):
        checkpoint_resume.write_checkpoint_receipt(corrupt, identity=identity, num_timesteps=1)

    checkpoint = tmp_path / "valid.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    with pytest.raises(ValueError, match="must be positive"):
        checkpoint_resume.write_checkpoint_receipt(checkpoint, identity=identity, num_timesteps=0)
    with pytest.raises(ValueError, match="sidecar"):
        checkpoint_resume.write_checkpoint_receipt(
            checkpoint, identity=identity, num_timesteps=1, training_runtime_sha256="0" * 64
        )


def test_receipt_validation_accepts_legacy_only_when_runtime_is_optional(tmp_path: Path) -> None:
    checkpoint = tmp_path / "legacy.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    identity = {"campaign_id": "legacy"}
    checkpoint_resume.write_checkpoint_receipt(checkpoint, identity=identity, num_timesteps=4)

    with pytest.raises(ValueError, match="no resumable"):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint, expected_identity=identity, maximum_timesteps=8
        )
    receipt = checkpoint_resume.validate_checkpoint_receipt(
        checkpoint,
        expected_identity=identity,
        maximum_timesteps=8,
        require_training_runtime=False,
    )
    assert receipt["num_timesteps"] == 4


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value.update(checkpoint="foreign.zip"), "identity"),
        (lambda value: value.update(identity={"campaign_id": "other"}), "identity"),
        (lambda value: value.update(num_timesteps="bad"), "step or hash"),
        (lambda value: value.update(num_timesteps=9), "outside the registered"),
        (lambda value: value.update(checkpoint_sha256="0" * 64), "content hash"),
    ],
)
def test_receipt_validation_rejects_altered_identity_budget_and_hash(
    tmp_path: Path, mutate: object, message: str
) -> None:
    checkpoint = tmp_path / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    identity: dict[str, object] = {"campaign_id": "bound"}
    checkpoint_resume.write_checkpoint_receipt(checkpoint, identity=identity, num_timesteps=4)
    receipt_path = Path(f"{checkpoint}.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    mutate(receipt)  # type: ignore[operator]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint,
            expected_identity=identity,
            maximum_timesteps=8,
            require_training_runtime=False,
        )


def test_receipt_validation_rejects_unreadable_checkpoint_archive(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(b"not a zip archive")
    identity: dict[str, object] = {"campaign_id": "bound"}
    receipt = {
        "schema_version": checkpoint_resume.RECEIPT_SCHEMA_VERSION,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "num_timesteps": 4,
        "identity": identity,
    }
    Path(f"{checkpoint}.json").write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match="archive is unreadable"):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint,
            expected_identity=identity,
            maximum_timesteps=8,
            require_training_runtime=False,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("training_runtime", "../runtime", "runtime state path"),
        ("training_runtime_sha256", "bad", "runtime state digest"),
    ],
)
def test_resumable_receipt_rejects_unsafe_runtime_metadata(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    checkpoint = tmp_path / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    identity: dict[str, object] = {"campaign_id": "bound"}
    _write_resumable_receipt(checkpoint, identity)
    receipt_path = Path(f"{checkpoint}.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt[field] = value
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint, expected_identity=identity, maximum_timesteps=8
        )


def test_resumable_receipt_rejects_changed_runtime_sidecar(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    identity: dict[str, object] = {"campaign_id": "bound"}
    _write_resumable_receipt(checkpoint, identity)
    Path(f"{checkpoint}.runtime").write_bytes(b"changed runtime")

    with pytest.raises(ValueError, match="runtime content differs"):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint, expected_identity=identity, maximum_timesteps=8
        )


def test_receipt_validation_detects_corrupt_zip_member_crc(tmp_path: Path) -> None:
    checkpoint = tmp_path / "corrupt-member.zip"
    with ZipFile(checkpoint, "w", compression=0) as archive:
        archive.writestr("weights", b"checkpoint-payload")
    raw = bytearray(checkpoint.read_bytes())
    data_offset = raw.index(b"checkpoint-payload")
    raw[data_offset] ^= 0x01
    checkpoint.write_bytes(raw)
    identity = {"campaign_id": "corrupt-member"}
    receipt = {
        "schema_version": checkpoint_resume.RECEIPT_SCHEMA_VERSION,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "num_timesteps": 4,
        "identity": identity,
    }
    Path(f"{checkpoint}.json").write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match="corrupt member"):
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint,
            expected_identity=identity,
            maximum_timesteps=8,
            require_training_runtime=False,
        )


def test_receipt_identity_mismatch_names_each_differing_field(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("weights", "ok")
    recorded = {"campaign_id": "bound", "config_sha256": "aaa", "seed": 42}
    checkpoint_resume.write_checkpoint_receipt(checkpoint, identity=recorded, num_timesteps=4)
    expected = {"campaign_id": "bound", "config_sha256": "bbb", "seed": 43}

    with pytest.raises(ValueError) as caught:
        checkpoint_resume.validate_checkpoint_receipt(
            checkpoint,
            expected_identity=expected,
            maximum_timesteps=8,
            require_training_runtime=False,
        )
    message = str(caught.value)
    assert "config_sha256: recorded='aaa' expected='bbb'" in message
    assert "campaign config file changed" in message
    assert "seed: recorded=42 expected=43" in message
    assert "campaign_id" not in message

    accepted = checkpoint_resume.validate_checkpoint_receipt(
        checkpoint,
        expected_identity=expected,
        maximum_timesteps=8,
        require_training_runtime=False,
        accept_identity_mismatch=True,
    )
    assert accepted["num_timesteps"] == 4


def test_checkpoint_identity_differences_reports_absent_and_unreadable_identity() -> None:
    assert checkpoint_resume.checkpoint_identity_differences(
        {"seed": 1}, {"seed": 1, "fold": 0}
    ) == [
        "fold: recorded='<absent>' expected=0 (checkpoint belongs to a different walk-forward fold)"
    ]
    assert checkpoint_resume.checkpoint_identity_differences(None, {"seed": 1}) == [
        "receipt identity is missing or not an object"
    ]
