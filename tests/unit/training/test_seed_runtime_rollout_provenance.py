"""Tests for training-run PPO geometry provenance."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from omegaconf import OmegaConf

from training.runner.seed_runtime import SeedRunner


def test_seed_runner_records_effective_ppo_geometry_for_resumed_fit() -> None:
    runner: Any = object.__new__(SeedRunner)
    runner.context = SimpleNamespace(
        preparation=SimpleNamespace(
            configuration=SimpleNamespace(
                args=SimpleNamespace(algo="ppo"),
                cfg=OmegaConf.create({"ppo": {"n_steps": 16}}),
            )
        )
    )
    runner.model = SimpleNamespace(
        n_envs=2,
        n_steps=8,
        batch_size=4,
        n_epochs=3,
        num_timesteps=40,
        _n_updates=9,
    )
    runner.fit_result = SimpleNamespace(requested_steps=20)
    runner.initial_timesteps = 8
    runner.optimizer_updates_before = 3

    geometry = runner._ppo_rollout_geometry()

    assert geometry is not None
    assert geometry["aggregate_rollout_size"] == 16
    assert geometry["initial_timesteps_rollout_aligned"] is False
    assert geometry["requested_fit_steps"] == 20
    assert geometry["observed_fit_steps"] == 32
    assert geometry["ppo_epoch_updates"] == 6


def test_seed_runner_omits_ppo_geometry_for_off_policy_fits() -> None:
    runner: Any = object.__new__(SeedRunner)
    runner.context = SimpleNamespace(
        preparation=SimpleNamespace(
            configuration=SimpleNamespace(
                args=SimpleNamespace(algo="sac"),
                cfg=OmegaConf.create({}),
            )
        )
    )
    runner.fit_result = SimpleNamespace(requested_steps=20)

    assert runner._ppo_rollout_geometry() is None
