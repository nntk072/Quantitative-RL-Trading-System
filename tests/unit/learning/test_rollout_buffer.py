"""Frozen-batch GAE and returns for the rollout buffer (B10).

The Stable-Baselines3 ``DictRolloutBuffer`` computes advantages and returns on a fixed batch. An
independent reference loop of the same recurrence must reproduce them exactly: the TD error of each step
uses the next value and the next episode-done flag, and the advantage accumulates backwards with
``gamma * gae_lambda``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import DictRolloutBuffer

GAMMA = 0.99
LAMBDA = 0.95
STEPS = 12


def _frozen_batch() -> dict[str, np.ndarray[Any, Any]]:
    rng = np.random.default_rng(20261223)
    rewards = rng.normal(0.0, 1.0, size=STEPS).astype(np.float32)
    values = rng.normal(0.0, 1.0, size=STEPS).astype(np.float32)
    episode_starts = np.zeros(STEPS, dtype=np.float32)
    episode_starts[[0, 5, 9]] = 1.0
    return {"rewards": rewards, "values": values, "episode_starts": episode_starts}


def _reference(
    rewards: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
    episode_starts: np.ndarray[Any, Any],
    last_value: float,
    last_done: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """GAE and returns of the frozen batch, written as the recurrence (not as the buffer code)."""
    advantages = np.zeros(STEPS, dtype=np.float64)
    last_gae = 0.0
    for step in reversed(range(STEPS)):
        if step == STEPS - 1:
            next_non_terminal = 1.0 - last_done
            next_value = last_value
        else:
            next_non_terminal = 1.0 - episode_starts[step + 1]
            next_value = values[step + 1]
        delta = rewards[step] + GAMMA * next_value * next_non_terminal - values[step]
        last_gae = delta + GAMMA * LAMBDA * next_non_terminal * last_gae
        advantages[step] = last_gae
    return advantages, advantages + values


def _buffer(batch: dict[str, np.ndarray[Any, Any]]) -> DictRolloutBuffer:
    observation_space = spaces.Dict(
        {"x": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)}
    )
    action_space: Any = spaces.Discrete(2)
    buffer = DictRolloutBuffer(
        STEPS,
        observation_space,
        action_space,
        device="cpu",
        gamma=GAMMA,
        gae_lambda=LAMBDA,
        n_envs=1,
    )
    for step in range(STEPS):
        obs = {"x": np.full((1, 2), step / STEPS, dtype=np.float32)}
        buffer.add(
            obs,
            np.array([[step % 2]]),
            np.array([batch["rewards"][step]]),
            np.array([batch["episode_starts"][step]]),
            torch.tensor([[batch["values"][step]]], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
        )
    return buffer


@pytest.mark.parametrize("last_done", [0.0, 1.0])
def test_frozen_batch_advantages_and_returns_equal_the_reference(last_done: float) -> None:
    batch = _frozen_batch()
    last_value = 0.37
    buffer = _buffer(batch)
    buffer.compute_returns_and_advantage(
        last_values=torch.tensor([[last_value]], dtype=torch.float32),
        dones=np.array([last_done], dtype=np.float32),
    )
    want_adv, want_ret = _reference(
        batch["rewards"], batch["values"], batch["episode_starts"], last_value, last_done
    )
    np.testing.assert_allclose(buffer.advantages[:, 0], want_adv, rtol=0, atol=1e-5)
    np.testing.assert_allclose(buffer.returns[:, 0], want_ret, rtol=0, atol=1e-5)


def test_the_frozen_batch_is_reproducible() -> None:
    first = _frozen_batch()
    second = _frozen_batch()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
