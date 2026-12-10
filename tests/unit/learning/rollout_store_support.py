"""Seeded synthetic rollouts for the typed rollout store tests.

Every value is generated from an explicit seed. The episode flags are built
so that each row's ``episode_starts`` equals the previous row's ended flags,
which is the consistency rule the store enforces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from learning.rl.rollout_store import ArrayField, RolloutLayout, RolloutStep


def base_layout(
    *,
    n_steps: int = 5,
    n_envs: int = 3,
    float_dtype: type[np.floating] = np.float64,
    recurrent_dim: int | None = None,
    setup_mask_size: int | None = None,
) -> RolloutLayout:
    """Return the two-field layout used across the rollout tests."""
    return RolloutLayout(
        n_steps=n_steps,
        n_envs=n_envs,
        action_dim=2,
        observations={
            "seq": ArrayField(shape=(4, 3), dtype=np.dtype(np.float32)),
            "account": ArrayField(shape=(2,), dtype=np.dtype(np.float32)),
        },
        float_dtype=np.dtype(float_dtype),
        recurrent_dim=recurrent_dim,
        setup_mask_size=setup_mask_size,
    )


@dataclass(frozen=True, slots=True)
class SyntheticRollout:
    """Per-step arrays of one synthetic rollout, indexed ``[time, env, ...]``."""

    observations: dict[str, NDArray[Any]]
    terminal_observations: dict[str, NDArray[Any]]
    actions: NDArray[Any]
    rewards: NDArray[Any]
    values: NDArray[Any]
    log_probs: NDArray[Any]
    terminated: NDArray[Any]
    truncated: NDArray[Any]
    episode_starts: NDArray[Any]
    terminal_values: NDArray[Any]
    policy_versions: NDArray[Any]
    recurrent_states: NDArray[Any] | None
    setup_masks: NDArray[Any] | None
    setup_classes: NDArray[Any] | None
    last_values: NDArray[Any]

    def step(self, index: int) -> RolloutStep:
        """Return the rollout row at ``index`` as a :class:`RolloutStep`."""
        return RolloutStep(
            observations={name: value[index] for name, value in self.observations.items()},
            actions=self.actions[index],
            rewards=self.rewards[index],
            values=self.values[index],
            log_probs=self.log_probs[index],
            terminated=self.terminated[index],
            truncated=self.truncated[index],
            episode_starts=self.episode_starts[index],
            terminal_observations={
                name: value[index] for name, value in self.terminal_observations.items()
            },
            terminal_values=self.terminal_values[index],
            policy_versions=self.policy_versions[index],
            recurrent_states=None
            if self.recurrent_states is None
            else self.recurrent_states[index],
            setup_masks=None if self.setup_masks is None else self.setup_masks[index],
            setup_classes=None if self.setup_classes is None else self.setup_classes[index],
        )


def synthetic_rollout(
    layout: RolloutLayout,
    *,
    seed: int,
    terminate_p: float = 0.2,
    truncate_p: float = 0.15,
) -> SyntheticRollout:
    """Build a consistent seeded rollout for ``layout``.

    Termination and truncation are drawn independently per cell and made exclusive.
    Each row's episode start is the previous row's ended flag, and row zero starts
    episodes at random.
    """
    rng = np.random.default_rng(seed)
    steps, envs = layout.n_steps, layout.n_envs
    float_dtype = layout.float_dtype

    terminated = np.zeros((steps, envs), dtype=bool)
    truncated = np.zeros((steps, envs), dtype=bool)
    episode_starts = np.zeros((steps, envs), dtype=bool)
    episode_starts[0] = rng.random(envs) < 0.5
    for t in range(steps):
        draw = rng.random((envs,))
        terminated[t] = draw < terminate_p
        truncated[t] = (~terminated[t]) & (rng.random((envs,)) < truncate_p)
        if t + 1 < steps:
            episode_starts[t + 1] = terminated[t] | truncated[t]

    observations = {
        name: rng.standard_normal((steps, envs, *field.shape)).astype(field.dtype)
        for name, field in layout.observations.items()
    }
    terminal_observations = {
        name: rng.standard_normal((steps, envs, *field.shape)).astype(field.dtype)
        for name, field in layout.observations.items()
    }
    setup_masks: NDArray[Any] | None = None
    setup_classes: NDArray[Any] | None = None
    if layout.setup_mask_size is not None:
        setup_masks = rng.random((steps, envs, layout.setup_mask_size)) < 0.6
        setup_masks[..., 0] = True  # every row keeps category zero eligible
        choice = rng.integers(0, layout.setup_mask_size, size=(steps, envs))
        eligible = np.take_along_axis(setup_masks, choice[..., None], axis=2)[..., 0]
        setup_classes = np.where(eligible, choice, 0).astype(np.int64)

    return SyntheticRollout(
        observations=observations,
        terminal_observations=terminal_observations,
        actions=rng.uniform(-1.0, 1.0, (steps, envs, layout.action_dim)).astype(float_dtype),
        rewards=rng.standard_normal((steps, envs)).astype(float_dtype),
        values=rng.standard_normal((steps, envs)).astype(float_dtype),
        log_probs=(-rng.random((steps, envs)) * 3.0).astype(float_dtype),
        terminated=terminated,
        truncated=truncated,
        episode_starts=episode_starts,
        terminal_values=rng.standard_normal((steps, envs)).astype(float_dtype),
        policy_versions=rng.integers(0, 5, size=(steps, envs)).astype(np.int64),
        recurrent_states=(
            rng.standard_normal((steps, envs, layout.recurrent_dim)).astype(float_dtype)
            if layout.recurrent_dim is not None
            else None
        ),
        setup_masks=setup_masks,
        setup_classes=setup_classes,
        last_values=rng.standard_normal(envs).astype(float_dtype),
    )


def reference_advantages(
    rewards: NDArray[Any],
    values: NDArray[Any],
    terminated: NDArray[Any],
    truncated: NDArray[Any],
    terminal_values: NDArray[Any],
    last_values: NDArray[Any],
    *,
    gamma: float,
    gae_lambda: float,
) -> NDArray[Any]:
    """Compute advantages directly from the definition, as an independent oracle.

    ``A[t] = sum_k (gamma*lambda)^(k-t) * delta[k]``, summed over ``k >= t`` while no
    episode has ended before ``k``. ``delta[k]`` is ``r[k] + gamma*next_value - v[k]``,
    where ``next_value`` is zero after termination, the terminal value after truncation,
    and otherwise the next row's value (or ``last_values`` for the final row). Plain
    Python loops, float64 throughout.
    """
    steps, envs = rewards.shape
    advantages = np.zeros((steps, envs), dtype=np.float64)
    for env in range(envs):
        for start in range(steps):
            total = 0.0
            weight = 1.0
            for k in range(start, steps):
                following = float(last_values[env]) if k == steps - 1 else float(values[k + 1, env])
                if terminated[k, env]:
                    next_value = 0.0
                elif truncated[k, env]:
                    next_value = float(terminal_values[k, env])
                else:
                    next_value = following
                delta = float(rewards[k, env]) + gamma * next_value - float(values[k, env])
                total += weight * delta
                if terminated[k, env] or truncated[k, env]:
                    break
                weight *= gamma * gae_lambda
            advantages[start, env] = total
    return advantages
