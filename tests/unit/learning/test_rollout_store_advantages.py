"""Advantage and return correctness, causal isolation and checkpoint round trips for the rollout store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from gymnasium import spaces
from numpy.typing import NDArray
from stable_baselines3.common.buffers import RolloutBuffer

from learning.rl.rollout_store import RolloutLayout, RolloutStep, TypedRolloutStore
from tests.unit.learning.rollout_store_support import (
    base_layout,
    reference_advantages,
    synthetic_rollout,
)


def _store_from_arrays(
    layout: RolloutLayout,
    *,
    rewards: NDArray[Any],
    values: NDArray[Any],
    terminated: NDArray[Any],
    truncated: NDArray[Any],
    terminal_values: NDArray[Any],
    observation_fill: float = 0.0,
) -> TypedRolloutStore:
    """Write explicit per-row arrays into a store, deriving episode starts from the flags."""
    store = TypedRolloutStore(layout)
    envs = layout.n_envs
    ended = terminated | truncated
    for step in range(layout.n_steps):
        starts = np.zeros(envs, dtype=bool) if step == 0 else ended[step - 1]
        fill = {
            name: np.full((envs, *field.shape), observation_fill, dtype=field.dtype)
            for name, field in layout.observations.items()
        }
        store.add(
            RolloutStep(
                observations=fill,
                actions=np.zeros((envs, layout.action_dim)),
                rewards=rewards[step],
                values=values[step],
                log_probs=np.zeros(envs),
                terminated=terminated[step],
                truncated=truncated[step],
                episode_starts=starts,
                terminal_observations=fill,
                terminal_values=terminal_values[step],
                policy_versions=np.zeros(envs, dtype=np.int64),
            )
        )
    return store


def test_hand_calculated_truncation_fixture() -> None:
    # One environment, three steps, gamma = lambda = 0.5. Step 1 is truncated, so
    # it bootstraps from its terminal value (3.0), and step 2 starts a new episode.
    layout = base_layout(n_steps=3, n_envs=1)
    store = _store_from_arrays(
        layout,
        rewards=np.array([[1.0], [2.0], [4.0]]),
        values=np.array([[0.5], [1.0], [2.0]]),
        terminated=np.array([[False], [False], [False]]),
        truncated=np.array([[False], [True], [False]]),
        terminal_values=np.array([[0.0], [3.0], [0.0]]),
    )
    assert store.array("episode_start")[:, 0].tolist() == [False, False, True]

    store.compute_returns_and_advantages(np.array([5.0]), gamma=0.5, gae_lambda=0.5)

    # delta = [1.0, 2.5, 4.5]; A2 = 4.5; A1 = 2.5 (cut); A0 = 1.0 + 0.25 * 2.5 = 1.625.
    np.testing.assert_allclose(store.array("advantage")[:, 0], [1.625, 2.5, 4.5], atol=1e-12)
    np.testing.assert_allclose(store.array("return")[:, 0], [2.125, 3.5, 6.5], atol=1e-12)


def test_hand_calculated_termination_fixture() -> None:
    # Same numbers, but step 1 terminates. Its next value is zero, not the terminal value.
    layout = base_layout(n_steps=3, n_envs=1)
    store = _store_from_arrays(
        layout,
        rewards=np.array([[1.0], [2.0], [4.0]]),
        values=np.array([[0.5], [1.0], [2.0]]),
        terminated=np.array([[False], [True], [False]]),
        truncated=np.array([[False], [False], [False]]),
        terminal_values=np.array([[0.0], [99.0], [0.0]]),
    )

    store.compute_returns_and_advantages(np.array([5.0]), gamma=0.5, gae_lambda=0.5)

    # delta1 = 2 - 1 = 1.0 (terminal value 99.0 is ignored); A0 = 1.0 + 0.25 * 1.0.
    np.testing.assert_allclose(store.array("advantage")[:, 0], [1.25, 1.0, 4.5], atol=1e-12)
    np.testing.assert_allclose(store.array("return")[:, 0], [1.75, 2.0, 6.5], atol=1e-12)


@pytest.mark.parametrize(
    ("gamma", "gae_lambda"),
    [(0.99, 0.95), (1.0, 1.0), (0.0, 0.7), (0.9, 0.0)],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_advantages_equal_the_definitional_reference(
    gamma: float, gae_lambda: float, seed: int
) -> None:
    layout = base_layout(n_steps=7, n_envs=4)
    rollout = synthetic_rollout(layout, seed=seed)
    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))

    store.compute_returns_and_advantages(rollout.last_values, gamma=gamma, gae_lambda=gae_lambda)

    expected = reference_advantages(
        rollout.rewards,
        rollout.values,
        rollout.terminated,
        rollout.truncated,
        rollout.terminal_values,
        rollout.last_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    np.testing.assert_allclose(store.array("advantage"), expected, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        store.array("return"), expected + rollout.values, rtol=0.0, atol=1e-10
    )


def test_float32_storage_matches_reference_within_storage_precision() -> None:
    layout = base_layout(n_steps=6, n_envs=3, float_dtype=np.float32)
    rollout = synthetic_rollout(layout, seed=7)
    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))

    store.compute_returns_and_advantages(rollout.last_values, gamma=0.99, gae_lambda=0.95)

    expected = reference_advantages(
        rollout.rewards,
        rollout.values,
        rollout.terminated,
        rollout.truncated,
        rollout.terminal_values,
        rollout.last_values,
        gamma=0.99,
        gae_lambda=0.95,
    )
    assert store.array("advantage").dtype == np.float32
    np.testing.assert_allclose(store.array("advantage"), expected, rtol=1e-5, atol=1e-5)


def test_advantage_does_not_read_the_next_episode() -> None:
    # Episode A is steps 0-1 and terminates at step 1. Episode B is steps 2-4.
    layout = base_layout(n_steps=5, n_envs=1, float_dtype=np.float64)
    rng = np.random.default_rng(31)
    rewards = rng.standard_normal((5, 1))
    values = rng.standard_normal((5, 1))
    terminated = np.array([[False], [True], [False], [False], [False]])
    truncated = np.zeros((5, 1), dtype=bool)
    terminal_values = np.zeros((5, 1))
    last_values = np.array([0.3])

    def advantages(
        reward_src: NDArray[Any],
        value_src: NDArray[Any],
        terminal_src: NDArray[Any],
        last: NDArray[Any],
    ) -> NDArray[Any]:
        store = _store_from_arrays(
            layout,
            rewards=reward_src,
            values=value_src,
            terminated=terminated,
            truncated=truncated,
            terminal_values=terminal_src,
        )
        store.compute_returns_and_advantages(last, gamma=0.9, gae_lambda=0.9)
        return store.array("advantage").copy()

    baseline = advantages(rewards, values, terminal_values, last_values)

    changed_rewards = rewards.copy()
    changed_rewards[2:] += 1000.0
    changed_values = values.copy()
    changed_values[2:] -= 500.0
    perturbed = advantages(changed_rewards, changed_values, terminal_values, np.array([-7.0]))

    np.testing.assert_array_equal(perturbed[:2], baseline[:2])
    assert not np.array_equal(perturbed[2:], baseline[2:])


def test_truncation_bootstraps_from_terminal_value_not_the_next_row() -> None:
    layout = base_layout(n_steps=3, n_envs=1, float_dtype=np.float64)
    rewards = np.array([[1.0], [2.0], [3.0]])
    values = np.array([[0.5], [1.0], [2.0]])
    truncated = np.array([[False], [True], [False]])
    terminated = np.zeros((3, 1), dtype=bool)

    def step_one(value_row: NDArray[Any], terminal: NDArray[Any]) -> float:
        store = _store_from_arrays(
            layout,
            rewards=rewards,
            values=value_row,
            terminated=terminated,
            truncated=truncated,
            terminal_values=terminal,
        )
        store.compute_returns_and_advantages(np.array([0.0]), gamma=0.9, gae_lambda=0.9)
        return float(store.array("advantage")[1, 0])

    terminal = np.array([[0.0], [4.0], [0.0]])
    baseline = step_one(values, terminal)
    shifted_next = values.copy()
    shifted_next[2] = 1e6  # the reset observation of the next episode
    assert step_one(shifted_next, terminal) == baseline
    assert step_one(values, terminal + 1.0) != baseline


def test_last_values_matter_only_when_the_final_row_continues() -> None:
    layout = base_layout(n_steps=3, n_envs=1, float_dtype=np.float64)
    rng = np.random.default_rng(5)
    rewards = rng.standard_normal((3, 1))
    values = rng.standard_normal((3, 1))
    zeros = np.zeros((3, 1), dtype=bool)

    def final_advantage(final_terminated: bool, last: float) -> NDArray[Any]:
        terminated = zeros.copy()
        terminated[2, 0] = final_terminated
        store = _store_from_arrays(
            layout,
            rewards=rewards,
            values=values,
            terminated=terminated,
            truncated=zeros,
            terminal_values=np.zeros((3, 1)),
        )
        store.compute_returns_and_advantages(np.array([last]), gamma=0.95, gae_lambda=0.9)
        return store.array("advantage").copy()

    np.testing.assert_array_equal(final_advantage(True, 1.0), final_advantage(True, -50.0))
    assert not np.array_equal(final_advantage(False, 1.0), final_advantage(False, -50.0))


def test_advantages_ignore_observations_entirely() -> None:
    layout = base_layout(n_steps=4, n_envs=2, float_dtype=np.float64)
    rollout = synthetic_rollout(layout, seed=13)

    def run(observation_fill: float) -> NDArray[Any]:
        store = TypedRolloutStore(layout)
        for index in range(layout.n_steps):
            step = rollout.step(index)
            store.add(
                RolloutStep(
                    observations={
                        name: np.full_like(value, observation_fill)
                        for name, value in step.observations.items()
                    },
                    actions=step.actions,
                    rewards=step.rewards,
                    values=step.values,
                    log_probs=step.log_probs,
                    terminated=step.terminated,
                    truncated=step.truncated,
                    episode_starts=step.episode_starts,
                    terminal_observations=step.terminal_observations,
                    terminal_values=step.terminal_values,
                    policy_versions=step.policy_versions,
                )
            )
        store.compute_returns_and_advantages(rollout.last_values, gamma=0.9, gae_lambda=0.9)
        return store.array("advantage").copy()

    np.testing.assert_array_equal(run(0.0), run(12345.0))


@pytest.mark.parametrize(("gamma", "gae_lambda"), [(-0.1, 0.9), (0.9, 1.5), (float("nan"), 0.9)])
def test_compute_rejects_factors_outside_the_unit_interval(gamma: float, gae_lambda: float) -> None:
    layout = base_layout(n_steps=2, n_envs=1)
    rollout = synthetic_rollout(layout, seed=0)
    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))
    with pytest.raises(ValueError, match="must be finite and in"):
        store.compute_returns_and_advantages(
            rollout.last_values, gamma=gamma, gae_lambda=gae_lambda
        )


def test_compute_requires_a_full_rollout_and_valid_bootstrap() -> None:
    layout = base_layout(n_steps=2, n_envs=3)
    store = TypedRolloutStore(layout)
    with pytest.raises(RuntimeError, match="full rollout"):
        store.compute_returns_and_advantages(np.zeros(3), gamma=0.9, gae_lambda=0.9)

    rollout = synthetic_rollout(layout, seed=1)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))
    with pytest.raises(ValueError, match="last_values must have shape"):
        store.compute_returns_and_advantages(np.zeros(2), gamma=0.9, gae_lambda=0.9)


def test_matches_sb3_rollout_buffer_without_truncation() -> None:
    # Only terminations, so SB3's episode-start and done semantics describe the same
    # bootstrapping as the typed store.
    layout = base_layout(n_steps=6, n_envs=3, float_dtype=np.float32)
    rollout = synthetic_rollout(layout, seed=23, terminate_p=0.25, truncate_p=0.0)
    gamma, gae_lambda = 0.97, 0.9

    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))
    store.compute_returns_and_advantages(rollout.last_values, gamma=gamma, gae_lambda=gae_lambda)

    reference = RolloutBuffer(
        buffer_size=layout.n_steps,
        observation_space=spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
        action_space=spaces.Box(-1.0, 1.0, (layout.action_dim,), dtype=np.float32),
        device="cpu",
        gamma=gamma,
        gae_lambda=gae_lambda,
        n_envs=layout.n_envs,
    )
    for index in range(layout.n_steps):
        reference.add(
            obs=np.ascontiguousarray(rollout.observations["account"][index]),
            action=rollout.actions[index],
            reward=rollout.rewards[index],
            episode_start=rollout.episode_starts[index].astype(np.float32),
            value=torch.as_tensor(rollout.values[index]),
            log_prob=torch.as_tensor(rollout.log_probs[index]),
        )
    reference.compute_returns_and_advantage(
        last_values=torch.as_tensor(rollout.last_values),
        dones=rollout.terminated[-1].astype(np.float32),
    )

    np.testing.assert_allclose(store.array("advantage"), reference.advantages, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(store.array("return"), reference.returns, rtol=1e-5, atol=1e-5)


def _full_store(seed: int) -> tuple[TypedRolloutStore, Any]:
    layout = base_layout(n_steps=4, n_envs=3, recurrent_dim=2, setup_mask_size=3)
    rollout = synthetic_rollout(layout, seed=seed)
    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.99, gae_lambda=0.95)
    return store, rollout


def _assert_same_state(left: TypedRolloutStore, right: TypedRolloutStore) -> None:
    a, b = left.state_dict(), right.state_dict()
    assert a["position"] == b["position"]
    assert a["advantages_ready"] == b["advantages_ready"]
    assert a["layout"] == b["layout"]
    assert list(a["arrays"]) == list(b["arrays"])
    for key, array in a["arrays"].items():
        np.testing.assert_array_equal(array, b["arrays"][key])


def _minibatch_signature(store: TypedRolloutStore, seed: int) -> list[NDArray[Any]]:
    signature: list[NDArray[Any]] = []
    for batch in store.minibatches(batch_size=5, rng=np.random.default_rng(seed)):
        signature.append(batch.indices)
        signature.append(batch.advantages)
        signature.append(batch.returns)
        signature.append(batch.observations["seq"].reshape(len(batch.indices), -1))
    return signature


def test_in_memory_state_round_trip_resumes_identically() -> None:
    original, _ = _full_store(seed=41)
    restored = TypedRolloutStore(original.layout)

    restored.load_state_dict(original.state_dict())

    _assert_same_state(original, restored)
    for left, right in zip(
        _minibatch_signature(original, 9), _minibatch_signature(restored, 9), strict=True
    ):
        np.testing.assert_array_equal(left, right)


def test_npz_checkpoint_round_trip_preserves_layout_and_arrays(tmp_path: Path) -> None:
    original, _ = _full_store(seed=42)
    path = tmp_path / "rollout_state.npz"

    original.save_npz(path)
    restored = TypedRolloutStore.load_npz(path)

    assert restored.layout == original.layout
    _assert_same_state(original, restored)
    assert restored.advantages_ready


def test_npz_archive_without_metadata_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, values=np.zeros(3))
    with pytest.raises(ValueError, match="has no rollout metadata"):
        TypedRolloutStore.load_npz(path)


def test_partial_rollout_round_trip_keeps_position_and_flags(tmp_path: Path) -> None:
    layout = base_layout(n_steps=4, n_envs=2)
    rollout = synthetic_rollout(layout, seed=44)
    partial = TypedRolloutStore(layout)
    for index in range(2):
        partial.add(rollout.step(index))
    path = tmp_path / "partial.npz"

    partial.save_npz(path)
    restored = TypedRolloutStore.load_npz(path)

    assert restored.position == 2
    assert not restored.full
    assert not restored.advantages_ready
    _assert_same_state(partial, restored)


def test_load_state_dict_refuses_every_mismatch_without_changing_the_store() -> None:
    source, _ = _full_store(seed=45)
    target, _ = _full_store(seed=46)
    before = target.state_dict()
    good = source.state_dict()

    def mutate(**overrides: Any) -> dict[str, Any]:
        state = {**good, "arrays": dict(good["arrays"])}
        state.update(overrides)
        return state

    wrong_array = dict(good["arrays"])
    wrong_array["reward"] = np.zeros((4, 2), dtype=np.float64)
    wrong_dtype = dict(good["arrays"])
    wrong_dtype["reward"] = np.zeros((4, 3), dtype=np.float32)
    missing_array = dict(good["arrays"])
    del missing_array["return"]
    other_layout = _layout_json_for(n_envs=5)

    refusals = [
        (mutate(schema="rollout-store-v0"), "unsupported rollout store schema"),
        (mutate(layout=other_layout), "layout does not match"),
        (mutate(position=9), "outside the layout"),
        (mutate(advantages_ready=1), "must be a boolean"),
        (mutate(position=2, advantages_ready=True), "only be ready for a full rollout"),
        (mutate(arrays=missing_array), "arrays do not match the layout"),
        (mutate(arrays=wrong_array), "must be float64 "),
        (mutate(arrays=wrong_dtype), "must be float64 "),
    ]
    for state, message in refusals:
        with pytest.raises(ValueError, match=message):
            target.load_state_dict(state)
        after = target.state_dict()
        assert after["position"] == before["position"]
        for key, array in before["arrays"].items():
            np.testing.assert_array_equal(after["arrays"][key], array)


def _layout_json_for(n_envs: int) -> dict[str, Any]:
    layout = base_layout(n_steps=4, n_envs=n_envs, recurrent_dim=2, setup_mask_size=3)
    layout_json: dict[str, Any] = TypedRolloutStore(layout).state_dict()["layout"]
    return layout_json
