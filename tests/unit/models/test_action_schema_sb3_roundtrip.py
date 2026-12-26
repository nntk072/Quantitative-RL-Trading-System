"""CPU-only SB3 persistence contract for versioned action semantics."""

from typing import Any, cast

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from artifacts.config_snapshot import write_config_snapshot
from artifacts.identity import artifact_id, file_sha256
from decisioning.actions import build_action_schema, build_discrete_trading_action_schema
from learning.rl.agent import (
    bind_discrete_action_schema,
    validate_model_action_schema,
    validate_model_discrete_action_schema,
)
from learning.rl.checkpoint import load_sb3_checkpoint


class _TinyEnv(gym.Env[npt.NDArray[np.float32], npt.NDArray[np.float32]]):
    def __init__(self) -> None:
        self.observation_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(3, dtype=np.float32), {}

    def step(
        self, action: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        return np.zeros(3, dtype=np.float32), 0.0, True, False, {}


class _TinyDiscreteEnv(gym.Env[npt.NDArray[np.float32], np.int64]):
    def __init__(self) -> None:
        self.observation_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.action_space = spaces.Discrete(20)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(3, dtype=np.float32), {}

    def step(
        self, action: np.int64
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        return np.zeros(3, dtype=np.float32), 0.0, True, False, {}


def test_version_and_layout_survive_sb3_save_load_without_training(tmp_path):
    schema = build_action_schema(has_direction=True)
    model = PPO("MlpPolicy", _TinyEnv(), n_steps=2, batch_size=2, device="cpu")
    cast(Any, model)._action_schema_version = schema.version
    cast(Any, model)._action_layout_key = schema.key
    path = tmp_path / "schema_saved.zip"
    model.save(path)

    loaded = PPO.load(path, device="cpu")
    assert cast(Any, loaded)._action_schema_version == schema.version
    assert cast(Any, loaded)._action_layout_key == schema.key
    validate_model_action_schema(loaded, schema)

    same_width_other_layout = build_action_schema(has_sl_mode=True)
    assert same_width_other_layout.width == schema.width
    with pytest.raises(ValueError, match="layout"):
        validate_model_action_schema(loaded, same_width_other_layout)


def test_discrete_action_contract_survives_sb3_save_load(tmp_path):
    schema = build_discrete_trading_action_schema()
    model = PPO("MlpPolicy", _TinyDiscreteEnv(), n_steps=2, batch_size=2, device="cpu")
    bind_discrete_action_schema(model, schema)
    path = tmp_path / "discrete_schema_saved.zip"
    model.save(path)

    loaded = PPO.load(path, device="cpu")

    assert validate_model_discrete_action_schema(loaded, schema, schema.to_dict()) == "verified"
    assert cast(Any, loaded)._action_schema["coordinates"] == list(schema.names)


def test_frozen_cpu_checkpoint_load_reproduces_prediction_and_identity(tmp_path):
    torch.manual_seed(1729)
    frozen_config = {
        "algorithm": "ppo",
        "device": "cpu",
        "seed": 1729,
        "observation_shape": [3],
        "action_shape": [6],
        "policy": "MlpPolicy",
    }
    config_path = write_config_snapshot(tmp_path, frozen_config)
    model = PPO("MlpPolicy", _TinyEnv(), n_steps=2, batch_size=2, device="cpu", seed=1729)
    checkpoint_path = tmp_path / "synthetic_policy.zip"
    model.save(checkpoint_path)

    config_digest = file_sha256(config_path)
    checkpoint_digest = file_sha256(checkpoint_path)
    identity = artifact_id(
        "model_checkpoint",
        {"config_sha256": config_digest, "checkpoint_sha256": checkpoint_digest},
    )
    frozen_observation = np.array([0.25, -0.5, 0.75], dtype=np.float32)
    expected_prediction, _ = model.predict(frozen_observation, deterministic=True)

    loaded = load_sb3_checkpoint(checkpoint_path, device="cpu", algo="ppo")
    actual_prediction, _ = loaded.predict(frozen_observation, deterministic=True)

    np.testing.assert_array_equal(actual_prediction, expected_prediction)
    assert file_sha256(config_path) == config_digest
    assert file_sha256(checkpoint_path) == checkpoint_digest
    assert (
        artifact_id(
            "model_checkpoint",
            {
                "config_sha256": file_sha256(config_path),
                "checkpoint_sha256": file_sha256(checkpoint_path),
            },
        )
        == identity
    )
