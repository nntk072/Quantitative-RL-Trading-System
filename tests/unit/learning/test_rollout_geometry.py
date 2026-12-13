"""Tests for effective PPO rollout geometry and transition accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from learning.rl.rollout_geometry import ppo_rollout_geometry_manifest


def test_rollout_geometry_records_effective_batch_and_budget_rounding() -> None:
    model = SimpleNamespace(
        n_envs=16,
        n_steps=1024,
        batch_size=512,
        n_epochs=6,
        num_timesteps=2_015_232,
        _n_updates=738,
    )

    geometry = ppo_rollout_geometry_manifest(
        model,
        configured_n_steps=16_384,
        requested_fit_steps=2_000_000,
        initial_timesteps=0,
        optimizer_updates_before=0,
    )

    assert geometry == {
        "algorithm": "ppo",
        "n_envs": 16,
        "per_env_horizon": 1024,
        "aggregate_rollout_size": 16_384,
        "configured_n_steps": 16_384,
        "configured_rollout_matches_effective": True,
        "batch_size": 512,
        "minibatches_per_epoch": 32,
        "dropped_samples_per_epoch": 0,
        "n_epochs": 6,
        "expected_minibatches_per_rollout": 192,
        "expected_minibatches_per_fit": 23_616,
        "requested_fit_steps": 2_000_000,
        "predicted_fit_steps": 2_015_232,
        "predicted_final_timesteps": 2_015_232,
        "observed_fit_steps": 2_015_232,
        "observed_final_timesteps": 2_015_232,
        "prediction_matches_observed": True,
        "initial_timesteps_rollout_aligned": True,
        "expected_ppo_epoch_updates": 738,
        "ppo_epoch_updates": 738,
    }


def test_rollout_geometry_reports_batch_remainder_and_resumed_offset() -> None:
    model = SimpleNamespace(
        n_envs=2,
        n_steps=8,
        batch_size=6,
        n_epochs=2,
        num_timesteps=36,
        _n_updates=6,
    )

    geometry = ppo_rollout_geometry_manifest(
        model,
        configured_n_steps=16,
        requested_fit_steps=20,
        initial_timesteps=4,
        optimizer_updates_before=2,
    )

    assert geometry["aggregate_rollout_size"] == 16
    assert geometry["minibatches_per_epoch"] == 2
    assert geometry["dropped_samples_per_epoch"] == 4
    assert geometry["expected_minibatches_per_fit"] == 8
    assert geometry["predicted_fit_steps"] == 32
    assert geometry["observed_fit_steps"] == 32
    assert geometry["initial_timesteps_rollout_aligned"] is False
    assert geometry["ppo_epoch_updates"] == 4


def test_rollout_geometry_handles_none_updates_and_rejects_invalid_inputs() -> None:
    model_no_updates = SimpleNamespace(
        n_envs=2,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        num_timesteps=8,
        _n_updates=None,
    )
    geometry = ppo_rollout_geometry_manifest(
        model_no_updates,
        configured_n_steps=8,
        requested_fit_steps=8,
    )
    assert geometry["ppo_epoch_updates"] is None

    with pytest.raises(ValueError, match="n_envs must be an integer >= 1"):
        ppo_rollout_geometry_manifest(
            SimpleNamespace(n_envs=True, n_steps=4, batch_size=4, n_epochs=1, num_timesteps=8),
            configured_n_steps=8,
            requested_fit_steps=8,
        )
    with pytest.raises(ValueError, match="n_envs must be an integer >= 1"):
        ppo_rollout_geometry_manifest(
            SimpleNamespace(n_envs="bad", n_steps=4, batch_size=4, n_epochs=1, num_timesteps=8),
            configured_n_steps=8,
            requested_fit_steps=8,
        )
    with pytest.raises(ValueError, match="num_timesteps cannot be less than initial_timesteps"):
        ppo_rollout_geometry_manifest(
            SimpleNamespace(n_envs=2, n_steps=4, batch_size=4, n_epochs=1, num_timesteps=4),
            configured_n_steps=8,
            requested_fit_steps=8,
            initial_timesteps=8,
        )
    with pytest.raises(ValueError, match="cannot be less than optimizer_updates_before"):
        ppo_rollout_geometry_manifest(
            SimpleNamespace(
                n_envs=2, n_steps=4, batch_size=4, n_epochs=1, num_timesteps=8, _n_updates=1
            ),
            configured_n_steps=8,
            requested_fit_steps=8,
            optimizer_updates_before=3,
        )


def test_rollout_geometry_rejects_negative_fit_budget() -> None:
    model = SimpleNamespace(n_envs=1, n_steps=8, batch_size=8, n_epochs=1, num_timesteps=0)

    with pytest.raises(ValueError, match="requested_fit_steps"):
        ppo_rollout_geometry_manifest(
            model,
            configured_n_steps=8,
            requested_fit_steps=-1,
        )
