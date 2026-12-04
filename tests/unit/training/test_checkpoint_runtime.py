from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from training.artifacts.checkpoint_runtime import (
    TrainingRuntimeRestoreCallback,
    capture_callback_states,
    capture_training_runtime,
    restore_training_runtime,
)


class _CheckpointEnv:
    def __init__(self) -> None:
        self.value = 0

    def checkpoint_state(self) -> dict[str, int]:
        return {"value": self.value}

    def restore_checkpoint_state(self, state: dict[str, int]) -> None:
        self.value = state["value"]


class _VectorEnv:
    def __init__(self, envs: list[_CheckpointEnv]) -> None:
        self.envs = envs
        self.num_envs = len(envs)

    def env_method(self, method_name: str, *args: Any, indices: int) -> list[Any]:
        return [getattr(self.envs[indices], method_name)(*args)]


class _Model:
    def __init__(self, env: _VectorEnv) -> None:
        self.env = env
        self.num_timesteps = 128
        self.device = "cpu"
        self._last_obs: dict[str, np.ndarray[Any, Any]] | None = {"x": np.array([1.0])}
        self._last_episode_starts: np.ndarray[Any, Any] | None = np.array([False])

    def get_env(self) -> _VectorEnv:
        return self.env


class _StatefulCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.rollouts = 0

    def _on_training_start(self) -> None:
        self.rollouts = 0

    def _on_step(self) -> bool:
        return True


def test_training_runtime_restores_environment_observation_and_random_streams() -> None:
    env = _CheckpointEnv()
    env.value = 19
    model = _Model(_VectorEnv([env]))
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)

    state = capture_training_runtime(model)
    expected_random = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    env.value = -1
    model._last_obs = None
    model._last_episode_starts = None
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    restore_training_runtime(model, state)

    assert env.value == 19
    np.testing.assert_array_equal(model._last_obs["x"], np.array([1.0]))  # type: ignore[index]
    np.testing.assert_array_equal(model._last_episode_starts, np.array([False]))
    assert random.random() == expected_random
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(3), expected_torch)


def test_training_runtime_refuses_vector_environment_count_mismatch() -> None:
    state = capture_training_runtime(_Model(_VectorEnv([_CheckpointEnv()])))
    model = _Model(_VectorEnv([_CheckpointEnv(), _CheckpointEnv()]))

    with pytest.raises(ValueError, match="environment count"):
        restore_training_runtime(model, state)


def test_training_runtime_refuses_a_different_training_device() -> None:
    state = capture_training_runtime(_Model(_VectorEnv([_CheckpointEnv()])))
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    model.device = "cuda:0"

    with pytest.raises(ValueError, match="device differs"):
        restore_training_runtime(model, state)


def test_training_callback_runtime_restores_after_callback_start_hooks() -> None:
    callback = _StatefulCallback()
    callback.rollouts = 7
    states = capture_callback_states(CallbackList([callback]))
    callback.rollouts = 99
    callbacks: list[BaseCallback] = [callback]
    restore = TrainingRuntimeRestoreCallback(states, callbacks)
    callbacks.append(restore)
    callback_list = CallbackList(callbacks)
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    callback_list.init_callback(model)  # type: ignore[arg-type]
    callback_list.on_training_start({}, {})

    assert callback.rollouts == 7
