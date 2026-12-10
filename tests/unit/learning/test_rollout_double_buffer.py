"""Slot ownership, publish and release rules, timeouts and a threaded collector/learner overlap for the double buffer."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from learning.rl.rollout_double_buffer import RolloutDoubleBuffer, SlotState
from learning.rl.rollout_store import TypedRolloutStore
from tests.unit.learning.rollout_store_support import (
    SyntheticRollout,
    base_layout,
    synthetic_rollout,
)


def _fill(store: TypedRolloutStore, rollout: SyntheticRollout) -> None:
    for index in range(store.layout.n_steps):
        store.add(rollout.step(index))


def _snapshot(store: TypedRolloutStore) -> dict[str, np.ndarray[Any, Any]]:
    return {key: np.array(store.array(key)) for key in store.state_dict()["arrays"]}


def test_slots_cycle_through_collection_learning_and_release() -> None:
    layout = base_layout(n_steps=2, n_envs=2)
    buffer = RolloutDoubleBuffer(layout)
    rollout = synthetic_rollout(layout, seed=1)

    first = buffer.acquire_collection(timeout_s=1.0)
    second = buffer.acquire_collection(timeout_s=1.0)
    assert {first.slot, second.slot} == {0, 1}
    assert buffer.states == (SlotState.FILLING, SlotState.FILLING)
    with pytest.raises(TimeoutError, match="became free"):
        buffer.acquire_collection(timeout_s=0.01)

    _fill(first.store, rollout)
    buffer.publish(first)
    assert buffer.states[first.slot] is SlotState.READY

    learned = buffer.acquire_learning(timeout_s=1.0)
    assert learned.slot == first.slot
    np.testing.assert_array_equal(learned.store.array("reward"), rollout.rewards)
    buffer.release(learned)
    assert buffer.states[first.slot] is SlotState.FREE
    assert learned.store.position == 0
    assert not np.any(learned.store.array("reward"))


def test_publish_requires_a_full_rollout_and_the_owning_lease() -> None:
    layout = base_layout(n_steps=3, n_envs=2)
    buffer = RolloutDoubleBuffer(layout)
    rollout = synthetic_rollout(layout, seed=2)

    lease = buffer.acquire_collection(timeout_s=1.0)
    lease.store.add(rollout.step(0))
    with pytest.raises(ValueError, match="needs a full rollout"):
        buffer.publish(lease)
    assert buffer.states[lease.slot] is SlotState.FILLING

    for index in range(1, layout.n_steps):
        lease.store.add(rollout.step(index))
    buffer.publish(lease)
    with pytest.raises(RuntimeError, match="expected filling"):
        buffer.publish(lease)


def test_release_rejects_a_stale_lease() -> None:
    layout = base_layout(n_steps=1, n_envs=2)
    buffer = RolloutDoubleBuffer(layout)
    lease = buffer.acquire_collection(timeout_s=1.0)
    _fill(lease.store, synthetic_rollout(layout, seed=3))
    buffer.publish(lease)
    learned = buffer.acquire_learning(timeout_s=1.0)
    buffer.release(learned)
    with pytest.raises(RuntimeError, match="expected learning"):
        buffer.release(learned)


def test_learning_wait_times_out_when_no_slot_is_ready() -> None:
    buffer = RolloutDoubleBuffer(base_layout(n_steps=1, n_envs=1))
    with pytest.raises(TimeoutError, match="became ready"):
        buffer.acquire_learning(timeout_s=0.01)


def test_collector_fills_next_rollout_while_learner_reads_previous() -> None:
    layout = base_layout(n_steps=4, n_envs=3)
    buffer = RolloutDoubleBuffer(layout)
    rollouts = [synthetic_rollout(layout, seed=seed) for seed in (10, 11, 12)]

    learner_slot: list[int] = []
    learner_holds = threading.Event()
    second_published = threading.Event()
    errors: list[BaseException] = []

    def collect() -> None:
        try:
            for index, rollout in enumerate(rollouts):
                lease = buffer.acquire_collection(timeout_s=10.0)
                if index == 1:
                    # The learner holds rollout 0's slot while rollout 1 is written.
                    assert learner_holds.wait(timeout=10.0)
                    assert lease.slot != learner_slot[0]
                _fill(lease.store, rollout)
                buffer.publish(lease)
                if index == 1:
                    second_published.set()
        except BaseException as exc:  # surfaced to the main thread below
            errors.append(exc)

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()

    held = buffer.acquire_learning(timeout_s=10.0)
    learner_slot.append(held.slot)
    expected_first = _snapshot(held.store)
    learner_holds.set()
    assert second_published.wait(timeout=10.0)
    # Rollout 1 was written into the other slot. The held slot is unchanged.
    for key, value in expected_first.items():
        np.testing.assert_array_equal(held.store.array(key), value)
    np.testing.assert_array_equal(held.store.array("reward"), rollouts[0].rewards)
    buffer.release(held)

    for rollout in rollouts[1:]:
        lease = buffer.acquire_learning(timeout_s=10.0)
        np.testing.assert_array_equal(lease.store.array("reward"), rollout.rewards)
        buffer.release(lease)

    collector.join(timeout=10.0)
    assert not collector.is_alive()
    assert not errors
