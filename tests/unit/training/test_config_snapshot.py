from __future__ import annotations

import importlib

import pytest
from omegaconf import OmegaConf

import training.artifacts as training_artifacts
import training.configuration as training_configuration
from training.artifacts import write_run_config_snapshot


def test_artifact_package_reexports_its_declared_public_api() -> None:
    artifacts = importlib.reload(training_artifacts)

    assert artifacts.__all__
    assert len(artifacts.__all__) == len(set(artifacts.__all__))
    assert all(hasattr(artifacts, name) for name in artifacts.__all__)


def test_configuration_package_reexports_its_declared_public_api() -> None:
    configuration = importlib.reload(training_configuration)

    assert configuration.__all__ == ["resolve_variant", "train_args"]
    assert all(callable(getattr(configuration, name)) for name in configuration.__all__)


def test_run_config_snapshot_resolves_values_and_is_stable(tmp_path) -> None:
    config = OmegaConf.create(
        {
            "base": {"steps": 1000},
            "training": {"steps": "${base.steps}"},
        }
    )

    snapshot = write_run_config_snapshot(tmp_path, config)
    original = snapshot.read_text(encoding="utf-8")

    assert snapshot == tmp_path / "config.yaml"
    assert "steps: 1000" in original
    assert "${base.steps}" not in original
    assert write_run_config_snapshot(tmp_path, config) == snapshot
    assert snapshot.read_text(encoding="utf-8") == original


def test_run_config_snapshot_rejects_rewriting_run_identity(tmp_path) -> None:
    first = OmegaConf.create({"training": {"steps": 1000}})
    changed = OmegaConf.create({"training": {"steps": 2000}})
    write_run_config_snapshot(tmp_path, first)

    with pytest.raises(FileExistsError, match="snapshot already differs"):
        write_run_config_snapshot(tmp_path, changed)
