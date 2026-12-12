"""PPO updates on rollouts whose rewards are all zero, and the opt-in guard that skips them."""

from __future__ import annotations

from typing import Any, cast

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pytest
import torch
from omegaconf import OmegaConf
from stable_baselines3 import PPO

from learning.rl.agent import _validate_survival_objective_config
from learning.rl.update_guards import install_zero_reward_update_skip, rollout_has_reward_signal

_Array = npt.NDArray[np.float32]


class _ConstantRewardEnv(gym.Env[_Array, _Array]):
    """Box env whose every step pays the same reward."""

    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def __init__(self, reward: float) -> None:
        self._reward = reward
        self._rng = np.random.default_rng(0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[_Array, dict[str, Any]]:
        super().reset(seed=seed)
        return self._obs(), {}

    def step(self, action: _Array) -> tuple[_Array, float, bool, bool, dict[str, Any]]:
        return self._obs(), self._reward, False, False, {}

    def _obs(self) -> _Array:
        return self._rng.uniform(-1.0, 1.0, size=3).astype(np.float32)


def _model(reward: float) -> PPO:
    return PPO(
        "MlpPolicy",
        _ConstantRewardEnv(reward),
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        seed=0,
        device="cpu",
        verbose=0,
    )


def _actor_params(model: PPO) -> list[torch.Tensor]:
    policy = model.policy
    return [p.detach().clone() for p in policy.mlp_extractor.policy_net.parameters()] + [
        p.detach().clone() for p in policy.action_net.parameters()
    ]


def _changed(before: list[torch.Tensor], after: list[torch.Tensor]) -> bool:
    return any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


@pytest.mark.unit
def test_unguarded_ppo_moves_actor_on_all_zero_reward_rollout() -> None:
    """Without the guard, PPO takes actor steps on a rollout with no reward signal."""
    model = _model(reward=0.0)
    before = _actor_params(model)

    model.learn(total_timesteps=64)

    assert not rollout_has_reward_signal(model.rollout_buffer)
    assert _changed(before, _actor_params(model))


@pytest.mark.unit
def test_guard_skips_update_on_all_zero_reward_rollout() -> None:
    model = _model(reward=0.0)
    install_zero_reward_update_skip(model)
    before = _actor_params(model)

    model.learn(total_timesteps=128)

    assert not _changed(before, _actor_params(model))
    assert cast(Any, model)._zero_reward_updates_skipped == 2


@pytest.mark.unit
def test_guard_keeps_update_when_rollout_has_reward() -> None:
    model = _model(reward=0.5)
    install_zero_reward_update_skip(model)
    before = _actor_params(model)

    model.learn(total_timesteps=64)

    assert _changed(before, _actor_params(model))
    assert cast(Any, model)._zero_reward_updates_skipped == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        (np.zeros((4, 2), dtype=np.float32), False),
        (np.array([[0.0, 0.0], [0.0, -1e-9]], dtype=np.float32), True),
        (torch.zeros((4, 2)), False),
        (torch.tensor([[0.0], [2.0]]), True),
    ],
)
def test_rollout_has_reward_signal_accepts_numpy_and_torch(rewards: Any, expected: bool) -> None:
    buffer = type("Buffer", (), {"rewards": rewards})()

    assert rollout_has_reward_signal(buffer) is expected


@pytest.mark.unit
@pytest.mark.parametrize("enabled", [False, True])
def test_build_agent_installs_guard_only_when_configured(enabled: bool) -> None:
    from learning.rl.agent import build_agent
    from tests.unit.models.test_ppo_log_std import _ppo_cfg
    from tests.unit.models.test_sac_agent import make_env

    cfg = _ppo_cfg()
    cfg.ppo.skip_zero_reward_updates = enabled

    model = build_agent(make_env(continuous=True), cfg, arch="tcn", algo="ppo")

    assert hasattr(model, "_zero_reward_updates_skipped") is enabled


@pytest.mark.unit
def test_survival_reward_rejects_zero_reward_update_skip() -> None:
    """Sparse terminal survival rewards make most rollouts zero, so the guard must not apply."""
    cfg = OmegaConf.create(
        {
            "env": {"reward_mode": "survival"},
            "ppo": {"gamma": 1.0, "gae_lambda": 1.0, "skip_zero_reward_updates": True},
        }
    )

    with pytest.raises(ValueError, match="skip_zero_reward_updates"):
        _validate_survival_objective_config(cfg, "ppo")
