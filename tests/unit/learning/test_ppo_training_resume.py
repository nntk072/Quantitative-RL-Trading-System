from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from learning.rl.checkpoint import load_sb3_training_checkpoint
from learning.rl.learner import save_sb3_checkpoint
from training.artifacts.checkpoint_resume import write_checkpoint_receipt
from training.artifacts.checkpoint_runtime import (
    callbacks_with_restored_runtime,
    serialize_training_runtime,
    training_runtime_path,
    write_training_runtime_payload,
)


class _DeterministicEnv(gym.Env[np.ndarray[Any, Any], np.int64]):
    observation_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    action_space: spaces.Discrete[np.int64] = spaces.Discrete(2)

    def __init__(self) -> None:
        self.step_index = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        super().reset(seed=seed)
        del options
        self.step_index = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(
        self, action: np.int64
    ) -> tuple[np.ndarray[Any, Any], float, bool, bool, dict[str, Any]]:
        self.step_index += 1
        observation = np.array([float(self.step_index % 7) / 7.0], dtype=np.float32)
        reward = 1.0 if int(action) == self.step_index % 2 else -0.5
        return observation, reward, False, False, {"step_index": self.step_index}

    def checkpoint_state(self) -> dict[str, int]:
        return {"step_index": self.step_index}

    def restore_checkpoint_state(self, state: dict[str, int]) -> None:
        self.step_index = int(state["step_index"])


class _LearningRateCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.updates = 0

    def _on_training_start(self) -> None:
        self.updates = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.updates += 1
        for group in self.model.policy.optimizer.param_groups:
            group["lr"] = 1e-3 * (1.0 + self.updates / 10.0)


def _build_model(device: str = "cpu") -> PPO:
    return PPO(
        "MlpPolicy",
        DummyVecEnv([_DeterministicEnv]),
        n_steps=8,
        batch_size=4,
        n_epochs=2,
        learning_rate=1e-3,
        seed=917,
        policy_kwargs={"net_arch": [16]},
        device=device,
        verbose=0,
    )


def _parameters(model: PPO) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in model.policy.parameters()]


def _assert_split_training_matches(tmp_path: Path, *, device: str) -> None:
    uninterrupted = _build_model(device)
    uninterrupted_callback = _LearningRateCallback()
    uninterrupted.learn(total_timesteps=32, callback=uninterrupted_callback)
    expected = _parameters(uninterrupted)

    split = _build_model(device)
    split_callback = _LearningRateCallback()
    split.learn(total_timesteps=16, callback=split_callback)
    cast(Any, split)._checkpoint_callback_root = split_callback
    checkpoint = tmp_path / "ppo_ckpt_16_steps.zip"
    save_sb3_checkpoint(split, checkpoint.with_suffix(""))
    runtime_payload = serialize_training_runtime(split, split_callback)
    runtime_path = training_runtime_path(checkpoint)
    write_training_runtime_payload(runtime_path, runtime_payload)
    identity = {"phase": "train_seed", "requested_transitions": 32, "seed": 917}
    runtime_digest = hashlib.sha256(runtime_payload).hexdigest()
    write_checkpoint_receipt(
        checkpoint,
        identity=identity,
        num_timesteps=16,
        training_runtime_sha256=runtime_digest,
    )

    resumed = load_sb3_training_checkpoint(
        checkpoint,
        env=DummyVecEnv([_DeterministicEnv]),
        device=device,
        algo="ppo",
    )
    assert not hasattr(resumed, "_checkpoint_callback_root")
    resumed_callback = _LearningRateCallback()
    callbacks = callbacks_with_restored_runtime([resumed_callback], resumed)
    resumed.learn(total_timesteps=16, reset_num_timesteps=False, callback=callbacks)
    observed = _parameters(resumed)

    assert resumed.num_timesteps == 32
    assert len(observed) == len(expected)
    for actual, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)


def test_ppo_training_continuation_matches_uninterrupted_updates(tmp_path: Path) -> None:
    _assert_split_training_matches(tmp_path, device="cpu")


@pytest.mark.gpu
def test_cuda_ppo_training_continuation_matches_uninterrupted_updates(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for GPU checkpoint continuation parity")
    _assert_split_training_matches(tmp_path, device="cuda")
