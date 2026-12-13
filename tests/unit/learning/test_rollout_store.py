"""Layout, write validation, reset, read-only views and minibatch gathering for the rollout store."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from learning.rl.rollout_store import (
    ArrayField,
    RolloutLayout,
    RolloutStep,
    TypedRolloutStore,
)
from tests.unit.learning.rollout_store_support import base_layout, synthetic_rollout


def _filled_store(layout: RolloutLayout, seed: int = 3) -> tuple[TypedRolloutStore, Any]:
    rollout = synthetic_rollout(layout, seed=seed)
    store = TypedRolloutStore(layout)
    for index in range(layout.n_steps):
        store.add(rollout.step(index))
    return store, rollout


def test_array_field_rejects_bad_shape_and_unsupported_dtype() -> None:
    with pytest.raises(ValueError, match="positive integers"):
        ArrayField(shape=(0,), dtype=np.dtype(np.float32))
    with pytest.raises(ValueError, match="unsupported field dtype"):
        ArrayField(shape=(2,), dtype=np.dtype(np.complex64))


def test_array_field_normalises_shape_and_dtype() -> None:
    field = ArrayField(shape=[3, 4], dtype="float32")  # type: ignore[arg-type]
    assert field.shape == (3, 4)
    assert field.dtype == np.dtype(np.float32)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_steps": 0}, "n_steps must be positive"),
        ({"n_envs": 0}, "n_envs must be positive"),
        ({"action_dim": 0}, "action_dim must be positive"),
        ({"recurrent_dim": 0}, "recurrent_dim must be positive"),
        ({"setup_mask_size": 0}, "setup_mask_size must be positive"),
        ({"observations": {}}, "at least one observation field"),
        ({"observations": {"": ArrayField((1,), np.dtype(np.float32))}}, "must be non-empty"),
        ({"float_dtype": np.dtype(np.float16)}, "float32 or float64"),
    ],
)
def test_layout_rejects_invalid_dimensions(overrides: dict[str, Any], message: str) -> None:
    params: dict[str, Any] = {
        "n_steps": 2,
        "n_envs": 2,
        "action_dim": 1,
        "observations": {"obs": ArrayField((1,), np.dtype(np.float32))},
    }
    params.update(overrides)
    with pytest.raises(ValueError, match=message):
        RolloutLayout(**params)


def test_fresh_store_is_zeroed_with_declared_shapes() -> None:
    layout = base_layout(recurrent_dim=2, setup_mask_size=3)
    store = TypedRolloutStore(layout)

    assert store.position == 0
    assert not store.full
    assert not store.advantages_ready
    assert store.array("observation/seq").shape == (5, 3, 4, 3)
    assert store.array("observation/seq").dtype == np.float32
    assert store.array("action").shape == (5, 3, 2)
    assert store.array("policy_version").dtype == np.int64
    assert store.array("recurrent_state").shape == (5, 3, 2)
    assert store.array("setup_mask").dtype == np.bool_
    assert not store.array("setup_mask").any()
    assert not store.array("reward").any()


def test_array_view_is_read_only_and_unknown_keys_fail() -> None:
    store = TypedRolloutStore(base_layout())
    view = store.array("reward")
    with pytest.raises(ValueError, match="read-only"):
        view[0, 0] = 1.0
    with pytest.raises(KeyError, match="no stored array"):
        store.array("missing")


def test_add_writes_each_row_in_environment_order() -> None:
    layout = base_layout(n_steps=4, n_envs=3)
    store, rollout = _filled_store(layout)

    assert store.full
    np.testing.assert_array_equal(store.array("reward"), rollout.rewards)
    np.testing.assert_array_equal(store.array("value"), rollout.values)
    np.testing.assert_array_equal(store.array("log_prob"), rollout.log_probs)
    np.testing.assert_array_equal(store.array("action"), rollout.actions)
    np.testing.assert_array_equal(store.array("terminated"), rollout.terminated)
    np.testing.assert_array_equal(store.array("truncated"), rollout.truncated)
    np.testing.assert_array_equal(store.array("episode_start"), rollout.episode_starts)
    np.testing.assert_array_equal(store.array("policy_version"), rollout.policy_versions)
    np.testing.assert_array_equal(store.array("observation/seq"), rollout.observations["seq"])


def test_terminal_fields_keep_only_rows_that_ended() -> None:
    layout = base_layout(n_steps=4, n_envs=3)
    store, rollout = _filled_store(layout, seed=11)
    ended = rollout.terminated | rollout.truncated
    expected_obs = np.where(
        ended[..., None, None], rollout.terminal_observations["seq"], 0.0
    ).astype(np.float32)
    np.testing.assert_array_equal(store.array("terminal_observation/seq"), expected_obs)
    expected_tv = np.where(rollout.truncated, rollout.terminal_values, 0.0)
    np.testing.assert_array_equal(store.array("terminal_value"), expected_tv)


def test_reset_is_deterministic_and_clears_every_array() -> None:
    layout = base_layout(n_steps=3, n_envs=2, recurrent_dim=2, setup_mask_size=3)
    fresh = TypedRolloutStore(layout).state_dict()
    store, rollout = _filled_store(layout, seed=5)
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.9, gae_lambda=0.95)
    assert store.advantages_ready

    store.reset()

    after = store.state_dict()
    assert after["position"] == 0
    assert after["advantages_ready"] is False
    for key, array in fresh["arrays"].items():
        np.testing.assert_array_equal(after["arrays"][key], array)
        assert after["arrays"][key].dtype == array.dtype


def test_add_refuses_when_full_until_reset() -> None:
    layout = base_layout(n_steps=2, n_envs=2)
    store, rollout = _filled_store(layout)
    with pytest.raises(RuntimeError, match="rollout is full"):
        store.add(rollout.step(0))
    store.reset()
    store.add(rollout.step(0))
    assert store.position == 1


def _step_with(store_layout: RolloutLayout, **changes: Any) -> RolloutStep:
    step = synthetic_rollout(store_layout, seed=1).step(0)
    return replace(step, **changes)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"rewards": np.zeros(2)}, ValueError, "rewards must have shape"),
        ({"values": np.full(3, np.nan)}, ValueError, "values must be finite"),
        ({"log_probs": np.array([0, 0, 0])}, TypeError, "log_probs must be floating"),
        ({"terminated": np.array([1, 0, 0])}, TypeError, "terminated must be boolean"),
        ({"policy_versions": np.array([0, -1, 0])}, ValueError, "non-negative"),
        ({"actions": np.zeros((3, 3))}, ValueError, "actions must have shape"),
    ],
)
def test_add_rejects_malformed_fields(
    changes: dict[str, Any], error: type[Exception], message: str
) -> None:
    layout = base_layout()
    store = TypedRolloutStore(layout)
    step = _step_with(layout, **changes)
    with pytest.raises(error, match=message):
        store.add(step)


def test_add_rejects_terminated_and_truncated_together() -> None:
    layout = base_layout()
    store = TypedRolloutStore(layout)
    both = np.array([True, False, False])
    step = _step_with(layout, terminated=both, truncated=both, episode_starts=np.zeros(3, bool))
    with pytest.raises(ValueError, match="both terminated and truncated"):
        store.add(step)


def test_add_rejects_episode_start_that_contradicts_previous_row() -> None:
    layout = base_layout(n_steps=3, n_envs=3)
    store = TypedRolloutStore(layout)
    first = synthetic_rollout(layout, seed=2).step(0)
    store.add(replace(first, terminated=np.zeros(3, bool), truncated=np.zeros(3, bool)))
    # The previous row did not end, so the next row cannot start an episode.
    contradicting = replace(first, episode_starts=np.array([True, False, False]))
    with pytest.raises(ValueError, match="previous row's ended flags"):
        store.add(contradicting)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("observations", "observations fields differ"),
        ("terminal_observations", "terminal_observations fields differ"),
    ],
)
def test_add_requires_exactly_the_layout_observation_fields(field: str, message: str) -> None:
    layout = base_layout()
    store = TypedRolloutStore(layout)
    step = synthetic_rollout(layout, seed=4).step(0)
    observed = {"seq": step.observations["seq"], "extra": step.observations["seq"]}
    if field == "observations":
        changed = replace(step, observations=observed)
    else:
        changed = replace(step, terminal_observations=observed)
    with pytest.raises(ValueError, match=message):
        store.add(changed)


def test_recurrent_and_setup_fields_must_match_the_layout() -> None:
    plain = base_layout()
    store = TypedRolloutStore(plain)
    with_state = synthetic_rollout(base_layout(recurrent_dim=2), seed=6).step(0)
    with pytest.raises(ValueError, match="no recurrent state"):
        store.add(with_state)

    recurrent = base_layout(recurrent_dim=2)
    with pytest.raises(ValueError, match="requires recurrent_states"):
        TypedRolloutStore(recurrent).add(replace(with_state, recurrent_states=None))

    masked = base_layout(setup_mask_size=3)
    with pytest.raises(ValueError, match="no setup head"):
        store.add(replace(synthetic_rollout(masked, seed=7).step(0)))


def test_setup_head_rejects_ineligible_and_out_of_range_categories() -> None:
    layout = base_layout(setup_mask_size=3)
    store = TypedRolloutStore(layout)
    step = synthetic_rollout(layout, seed=8).step(0)

    empty_mask = np.zeros((3, 3), dtype=bool)
    with pytest.raises(ValueError, match="at least one category"):
        store.add(replace(step, setup_masks=empty_mask))

    mask = np.ones((3, 3), dtype=bool)
    with pytest.raises(ValueError, match="outside the setup mask"):
        store.add(replace(step, setup_masks=mask, setup_classes=np.array([0, 3, 0])))

    mask_without_choice = np.ones((3, 3), dtype=bool)
    mask_without_choice[0, 1] = False
    with pytest.raises(ValueError, match="not eligible under its mask"):
        store.add(replace(step, setup_masks=mask_without_choice, setup_classes=np.array([1, 0, 0])))


def test_rejected_write_changes_nothing() -> None:
    layout = base_layout(n_steps=3, n_envs=2)
    store, rollout = _filled_store(layout)
    store.reset()
    store.add(rollout.step(0))
    before = store.state_dict()

    broken = replace(rollout.step(1), rewards=np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="must be finite"):
        store.add(broken)

    after = store.state_dict()
    assert after["position"] == before["position"] == 1
    for key, array in before["arrays"].items():
        np.testing.assert_array_equal(after["arrays"][key], array)


def test_minibatches_cover_every_row_once_with_exact_count() -> None:
    layout = base_layout(n_steps=4, n_envs=3)
    store, rollout = _filled_store(layout)
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.99, gae_lambda=0.95)

    batches = list(store.minibatches(batch_size=5, rng=np.random.default_rng(0)))
    indices = np.concatenate([batch.indices for batch in batches])

    assert len(batches) == 3
    assert [len(batch.indices) for batch in batches] == [5, 5, 2]
    assert indices.size == layout.n_steps * layout.n_envs
    assert np.array_equal(np.sort(indices), np.arange(layout.n_steps * layout.n_envs))


def test_minibatch_rows_match_their_flat_source_rows() -> None:
    layout = base_layout(n_steps=3, n_envs=2, recurrent_dim=2, setup_mask_size=3)
    store, rollout = _filled_store(layout, seed=9)
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.9, gae_lambda=0.8)
    recurrent_states = rollout.recurrent_states
    setup_masks = rollout.setup_masks
    setup_classes = rollout.setup_classes
    assert recurrent_states is not None
    assert setup_masks is not None
    assert setup_classes is not None

    for batch in store.minibatches(batch_size=4, rng=np.random.default_rng(21)):
        steps, envs = np.divmod(batch.indices, layout.n_envs)
        np.testing.assert_array_equal(batch.actions, rollout.actions[steps, envs])
        np.testing.assert_array_equal(
            batch.observations["seq"], rollout.observations["seq"][steps, envs]
        )
        np.testing.assert_array_equal(batch.log_probs, rollout.log_probs[steps, envs])
        np.testing.assert_array_equal(batch.values, rollout.values[steps, envs])
        assert batch.recurrent_states is not None
        np.testing.assert_array_equal(batch.recurrent_states, recurrent_states[steps, envs])
        assert batch.setup_masks is not None
        np.testing.assert_array_equal(batch.setup_masks, setup_masks[steps, envs])
        assert batch.setup_classes is not None
        np.testing.assert_array_equal(batch.setup_classes, setup_classes[steps, envs])


def test_minibatch_order_is_reproducible_from_the_generator_state() -> None:
    layout = base_layout(n_steps=4, n_envs=3)
    store, rollout = _filled_store(layout)
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.99, gae_lambda=0.95)

    first = [b.indices for b in store.minibatches(4, np.random.default_rng(42))]
    second = [b.indices for b in store.minibatches(4, np.random.default_rng(42))]
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_minibatches_require_advantages_and_a_positive_batch() -> None:
    layout = base_layout(n_steps=2, n_envs=2)
    store, rollout = _filled_store(layout)
    with pytest.raises(RuntimeError, match="must run before minibatching"):
        list(store.minibatches(2, np.random.default_rng(0)))
    store.compute_returns_and_advantages(rollout.last_values, gamma=0.9, gae_lambda=0.9)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        list(store.minibatches(0, np.random.default_rng(0)))
