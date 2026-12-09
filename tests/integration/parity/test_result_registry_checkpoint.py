"""Checkpoint producer: publish only what the run manifest declares, and refuse the rest."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.checkpoint_completion import record_checkpoint
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryIntegrityError, RegistryLayout
from experiments.registry.run_completion import record_run_completion
from tests.integration.parity import result_registry_support as support
from training.configuration.variant_registry import EffectiveVariant, RunIdentity


@pytest.fixture
def run() -> tuple[EffectiveVariant, RunIdentity]:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    return variant, variant.run_identity(1)


def _checkpoint(tmp_path: Path, payload: bytes = b"weights-v1") -> tuple[Path, str]:
    path = tmp_path / "checkpoint.zip"
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def _manifest(sha256: str, **checkpoint: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"path": "checkpoint.zip", "sha256": sha256} | checkpoint
    return {"checkpoint": block, "completed_steps": 7}


def test_declared_checkpoint_is_published_with_its_kind_and_step(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    path, sha = _checkpoint(tmp_path)

    record_checkpoint(
        layout.root,
        identity=identity,
        attempt_number=1,
        manifest=_manifest(sha, kind="inference_only"),
        checkpoint_path=path,
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        row = con.execute("SELECT kind, step, artifact_sha256 FROM checkpoints").fetchall()
    finally:
        con.close()

    assert row == [("inference_only", 7, sha)]


def test_manifest_without_a_declared_kind_is_refused_and_nothing_is_written(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    path, sha = _checkpoint(tmp_path)

    with pytest.raises(ValueError, match="does not declare a checkpoint kind"):
        record_checkpoint(
            layout.root,
            identity=identity,
            attempt_number=1,
            manifest=_manifest(sha),
            checkpoint_path=path,
        )
    assert not layout.root.exists() or not any(layout.root.rglob("*.json"))


def test_unknown_kind_is_refused(tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]) -> None:
    _variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    path, sha = _checkpoint(tmp_path)

    with pytest.raises(ValueError, match="unknown checkpoint kind"):
        record_checkpoint(
            layout.root,
            identity=identity,
            attempt_number=1,
            manifest=_manifest(sha, kind="resume_maybe"),
            checkpoint_path=path,
        )


def test_checkpoint_bytes_that_differ_from_the_declared_hash_are_refused(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    path, _sha = _checkpoint(tmp_path, payload=b"tampered")

    with pytest.raises(RegistryIntegrityError, match="does not match the manifest"):
        record_checkpoint(
            layout.root,
            identity=identity,
            attempt_number=1,
            manifest=_manifest("0" * 64, kind="full_resume"),
            checkpoint_path=path,
        )


def test_a_real_ppo_checkpoint_from_the_training_save_path_is_published_as_resumable(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    import gymnasium as gym
    from stable_baselines3 import PPO

    from learning.rl.learner import save_sb3_checkpoint

    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    model = PPO(
        "MlpPolicy",
        gym.make("CartPole-v1"),
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        device="cpu",
        verbose=0,
        seed=0,
    )
    model.learn(total_timesteps=8)
    save_sb3_checkpoint(model, tmp_path / "ppo_ckpt")
    path = tmp_path / "ppo_ckpt.zip"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "checkpoint": {"path": path.name, "sha256": sha, "kind": "full_resume"},
        "completed_steps": int(model.num_timesteps),
    }

    record_checkpoint(
        layout.root,
        identity=identity,
        attempt_number=1,
        manifest=manifest,
        checkpoint_path=path,
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute("SELECT kind, step, artifact_sha256 FROM checkpoints").fetchall()
    finally:
        con.close()

    assert rows == [("full_resume", int(model.num_timesteps), sha)]
