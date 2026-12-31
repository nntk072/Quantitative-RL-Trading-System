"""CPU-only checkpoint contracts for the algorithms supported by Studio."""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO, SAC

from learning.rl.checkpoint import load_sb3_checkpoint
from learning.rl.learner import save_sb3_checkpoint


@pytest.mark.parametrize(
    ("algorithm", "name", "environment"),
    [(PPO, "ppo", "CartPole-v1"), (SAC, "sac", "Pendulum-v1")],
)
def test_studio_checkpoint_round_trip(
    tmp_path: Path, algorithm: type, name: str, environment: str
) -> None:
    env = gym.make(environment)
    try:
        observation, _ = env.reset(seed=17)
        model = algorithm("MlpPolicy", env, device="cpu", seed=17, policy_kwargs={"net_arch": [8]})
        expected, _ = model.predict(observation, deterministic=True)
        path = tmp_path / f"{name}.zip"
        save_sb3_checkpoint(model, path)
        restored = load_sb3_checkpoint(path, algo=name, device="cpu")
        actual, _ = restored.predict(observation, deterministic=True)
        np.testing.assert_array_equal(actual, expected)
        assert restored.observation_space == model.observation_space
        assert restored.action_space == model.action_space
    finally:
        env.close()


def test_studio_checkpoint_rejects_unsupported_algorithm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported SB3 checkpoint algorithm"):
        load_sb3_checkpoint(tmp_path / "missing.zip", algo="unknown", device="cpu")
