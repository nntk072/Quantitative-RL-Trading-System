"""Contracts joining hybrid PPO collection, environment clipping, and replay scoring."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from decisioning.trade_setup import TRADE_SETUP_CATEGORY_COUNT
from learning.rl.hybrid import HybridClampedStdMultiInputPolicy


class _HybridEnv(gym.Env[dict[str, np.ndarray[Any, Any]], np.ndarray[Any, Any]]):
    observation_space = spaces.Dict(
        {
            "state": spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
            "account": spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
            "trade_setup_mask": spaces.Box(
                0.0, 1.0, shape=(TRADE_SETUP_CATEGORY_COUNT,), dtype=np.float32
            ),
        }
    )
    action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def __init__(self) -> None:
        self.received_actions: list[np.ndarray[Any, Any]] = []

    def _observation(self) -> dict[str, np.ndarray[Any, Any]]:
        mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
        mask[1] = 1.0
        return {
            "state": np.zeros(4, dtype=np.float32),
            "account": np.zeros(3, dtype=np.float32),
            "trade_setup_mask": mask,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, Any]]:
        super().reset(seed=seed)
        del options
        self.received_actions.clear()
        return self._observation(), {}

    def step(
        self, action: np.ndarray[Any, Any]
    ) -> tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]:
        self.received_actions.append(np.array(action, copy=True))
        return self._observation(), 0.0, False, False, {}


class _ContinueRollout(BaseCallback):
    def _on_step(self) -> bool:
        return True


def test_hybrid_rollout_replays_raw_action_after_environment_clipping() -> None:
    environment = _HybridEnv()
    vector_env = DummyVecEnv([lambda: environment])
    model = PPO(
        HybridClampedStdMultiInputPolicy,
        vector_env,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        seed=17,
        verbose=0,
        policy_kwargs={
            "hybrid_action_coordinates": ("trade_setup", "stop", "risk", "target", "exit"),
            "net_arch": {"pi": [8], "vf": [8]},
        },
    )
    with torch.no_grad():
        action_net: Any = model.policy.action_net
        action_net.continuous_mean.weight.zero_()
        action_net.continuous_mean.bias.fill_(8.0)

    total_timesteps, _ = model._setup_learn(
        total_timesteps=2,
        tb_log_name="hybrid-rollout-contract",
        reset_num_timesteps=True,
        progress_bar=False,
    )
    assert total_timesteps == 2
    callback = _ContinueRollout()
    callback.init_callback(model)
    assert model.collect_rollouts(vector_env, callback, model.rollout_buffer, n_rollout_steps=2)

    stored_actions = model.rollout_buffer.actions[:2].reshape(-1, 5)
    assert np.any(stored_actions > 1.0)
    np.testing.assert_array_equal(
        np.asarray(environment.received_actions), np.clip(stored_actions, -1.0, 1.0)
    )

    samples = next(model.rollout_buffer.get(batch_size=2))
    _, replay_log_prob, _ = model.policy.evaluate_actions(samples.observations, samples.actions)
    replay_ratio = torch.exp(replay_log_prob - samples.old_log_prob)
    torch.testing.assert_close(replay_ratio, torch.ones_like(replay_ratio), rtol=0.0, atol=1e-6)
