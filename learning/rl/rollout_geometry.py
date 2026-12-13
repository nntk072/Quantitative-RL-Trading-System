"""Effective PPO rollout and transition-budget accounting."""

from __future__ import annotations

from typing import Any


def _integer(value: Any, name: str, *, minimum: int) -> int:
    """Parse an integer-valued number and enforce its inclusive lower bound.

    Args:
        value: Value to validate as an integer. Booleans are rejected even though ``bool`` is an ``int`` subclass.
        name: Field name used in any validation error.
        minimum: Inclusive minimum allowed value.

    Returns:
        The validated integer value.

    Raises:
        ValueError: If ``value`` is a bool, is not integer-valued, or is below ``minimum``.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if parsed != value or parsed < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return parsed


def ppo_rollout_geometry_manifest(
    model: Any,
    *,
    configured_n_steps: int,
    requested_fit_steps: int,
    initial_timesteps: int = 0,
    optimizer_updates_before: int = 0,
) -> dict[str, Any]:
    """Record the effective vector rollout geometry and the transition and update counts of one fit.

    The rollout size is ``n_envs * n_steps``. The predicted fit length rounds the requested
    steps up to whole rollouts. ``ppo_epoch_updates`` is ``None`` when the model has no
    ``_n_updates`` attribute.

    Args:
        model: Trained or partially trained PPO model. Read for ``n_envs``, ``n_steps``,
            ``batch_size``, ``n_epochs``, ``num_timesteps``, and optionally ``_n_updates``.
        configured_n_steps: Aggregate rollout setting supplied by configuration. Compared with the
            effective rollout size.
        requested_fit_steps: Additional transitions requested for this fit.
        initial_timesteps: Model transition count before this fit, including resume state.
        optimizer_updates_before: PPO epoch update count before this fit.

    Returns:
        JSON-compatible dict of rollout geometry, minibatch counts, predicted and observed fit
        lengths, and PPO epoch-update counts.

    Raises:
        ValueError: If any count is not an integer at or above its minimum, if
            ``num_timesteps`` is below ``initial_timesteps``, or if ``model._n_updates`` is below
            ``optimizer_updates_before``.
    """
    n_envs = _integer(getattr(model, "n_envs", None), "n_envs", minimum=1)
    per_env_horizon = _integer(getattr(model, "n_steps", None), "n_steps", minimum=1)
    batch_size = _integer(getattr(model, "batch_size", None), "batch_size", minimum=1)
    n_epochs = _integer(getattr(model, "n_epochs", None), "n_epochs", minimum=1)
    configured = _integer(configured_n_steps, "configured_n_steps", minimum=1)
    requested = _integer(requested_fit_steps, "requested_fit_steps", minimum=0)
    initial = _integer(initial_timesteps, "initial_timesteps", minimum=0)
    updates_before = _integer(optimizer_updates_before, "optimizer_updates_before", minimum=0)
    observed_final = _integer(getattr(model, "num_timesteps", None), "num_timesteps", minimum=0)
    if observed_final < initial:
        raise ValueError("num_timesteps cannot be less than initial_timesteps")

    rollout_size = n_envs * per_env_horizon
    rollout_count = (requested + rollout_size - 1) // rollout_size if requested else 0
    predicted_fit = rollout_count * rollout_size
    observed_fit = observed_final - initial
    minibatches_per_epoch, dropped_samples = divmod(rollout_size, batch_size)
    minibatches_per_rollout = minibatches_per_epoch * n_epochs
    updates_after_value = getattr(model, "_n_updates", None)
    if updates_after_value is None:
        epoch_updates = None
    else:
        epoch_updates = _integer(updates_after_value, "model._n_updates", minimum=0)
        epoch_updates -= updates_before
        if epoch_updates < 0:
            raise ValueError("model._n_updates cannot be less than optimizer_updates_before")

    return {
        "algorithm": "ppo",
        "n_envs": n_envs,
        "per_env_horizon": per_env_horizon,
        "aggregate_rollout_size": rollout_size,
        "configured_n_steps": configured,
        "configured_rollout_matches_effective": configured == rollout_size,
        "batch_size": batch_size,
        "minibatches_per_epoch": minibatches_per_epoch,
        "dropped_samples_per_epoch": dropped_samples,
        "n_epochs": n_epochs,
        "expected_minibatches_per_rollout": minibatches_per_rollout,
        "expected_minibatches_per_fit": rollout_count * minibatches_per_rollout,
        "requested_fit_steps": requested,
        "predicted_fit_steps": predicted_fit,
        "predicted_final_timesteps": initial + predicted_fit,
        "observed_fit_steps": observed_fit,
        "observed_final_timesteps": observed_final,
        "prediction_matches_observed": predicted_fit == observed_fit,
        "initial_timesteps_rollout_aligned": initial % rollout_size == 0,
        "expected_ppo_epoch_updates": rollout_count * n_epochs,
        "ppo_epoch_updates": epoch_updates,
    }


__all__ = ["ppo_rollout_geometry_manifest"]
