from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class _ActionCaptureEnv(gym.Env[np.ndarray[Any, Any], np.ndarray[Any, Any]]):
    observation_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def __init__(self) -> None:
        self.received_actions: list[np.ndarray[Any, Any]] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(2, dtype=np.float32), {}

    def step(
        self, action: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], float, bool, bool, dict[str, Any]]:
        self.received_actions.append(np.array(action, copy=True))
        return np.zeros(2, dtype=np.float32), 0.0, False, False, {}


def test_ppo_collector_clips_environment_action_but_stores_raw_action() -> None:
    env = _ActionCaptureEnv()
    vector_env = DummyVecEnv([lambda: env])
    model = PPO(
        "MlpPolicy",
        vector_env,
        n_steps=1,
        batch_size=1,
        normalize_advantage=False,
        device="cpu",
        seed=7,
    )
    action_net = cast(torch.nn.Linear, model.policy.action_net)
    with torch.no_grad():
        torch.nn.init.zeros_(action_net.weight)
        torch.nn.init.constant_(action_net.bias, 2.0)
        model.policy.log_std.fill_(-20.0)

    try:
        with patch.object(model, "train", return_value=None):
            model.learn(total_timesteps=1, progress_bar=False)
    finally:
        vector_env.close()

    raw_action = float(model.rollout_buffer.actions[0, 0, 0])
    environment_action = float(env.received_actions[0][0])
    assert raw_action > 1.5
    assert environment_action == 1.0
