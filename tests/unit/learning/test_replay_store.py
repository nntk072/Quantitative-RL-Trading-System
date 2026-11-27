"""Ring storage, eviction accounting, sampling bounds, state round-trips and SB3 sample equivalence for the replay store."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer

from learning.rl.replay_store import ReplayLayout, ReplayStep, TypedReplayStore
from learning.rl.rollout_store import ArrayField

N_ENVS = 2
OBS_DIM = 3
ACTION_DIM = 2


def _layout(capacity: int = 5) -> ReplayLayout:
    return ReplayLayout(
        capacity=capacity,
        n_envs=N_ENVS,
        action_dim=ACTION_DIM,
        observations={"vec": ArrayField(shape=(OBS_DIM,), dtype=np.dtype(np.float32))},
    )


def _row(rng: np.random.Generator) -> dict[str, np.ndarray[Any, Any]]:
    """Return one synthetic row with exclusive terminated and truncated flags."""
    terminated = rng.random(N_ENVS) < 0.2
    truncated = (~terminated) & (rng.random(N_ENVS) < 0.25)
    return {
        "obs": rng.normal(size=(N_ENVS, OBS_DIM)).astype(np.float32),
        "next_obs": rng.normal(size=(N_ENVS, OBS_DIM)).astype(np.float32),
        "action": rng.uniform(-1.0, 1.0, size=(N_ENVS, ACTION_DIM)).astype(np.float32),
        "reward": rng.normal(size=N_ENVS).astype(np.float32),
        "terminated": terminated,
        "truncated": truncated,
    }


def _step(row: dict[str, np.ndarray[Any, Any]]) -> ReplayStep:
    return ReplayStep(
        observations={"vec": row["obs"]},
        next_observations={"vec": row["next_obs"]},
        actions=row["action"],
        rewards=row["reward"],
        terminated=row["terminated"],
        truncated=row["truncated"],
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"capacity": 0}, "capacity must be positive"),
        ({"n_envs": 0}, "n_envs must be positive"),
        ({"action_dim": 0}, "action_dim must be positive"),
        ({"observations": {}}, "at least one observation"),
        ({"observations": {"": ArrayField((1,), np.dtype(np.float32))}}, "non-empty"),
        ({"float_dtype": np.dtype(np.int64)}, "float32 or float64"),
    ],
)
def test_layout_rejects_invalid_dimensions(kwargs: dict[str, Any], message: str) -> None:
    base: dict[str, Any] = {
        "capacity": 4,
        "n_envs": 2,
        "action_dim": 1,
        "observations": {"vec": ArrayField((1,), np.dtype(np.float32))},
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ReplayLayout(**base)


def test_add_rejects_bad_rows_and_leaves_ring_unchanged() -> None:
    store = TypedReplayStore(_layout())
    row = _row(np.random.default_rng(0))
    store.add(_step(row))
    before = store.array("reward").copy()

    bad_shape = dict(row, reward=np.zeros(N_ENVS + 1, dtype=np.float32))
    with pytest.raises(ValueError, match="reward must have shape"):
        store.add(_step(bad_shape))
    non_finite = dict(row, action=np.full((N_ENVS, ACTION_DIM), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="must be finite"):
        store.add(_step(non_finite))
    both_flags = dict(
        row,
        terminated=np.array([True, False]),
        truncated=np.array([True, False]),
    )
    with pytest.raises(ValueError, match="both terminated and truncated"):
        store.add(_step(both_flags))
    wrong_kind = dict(row, terminated=np.zeros(N_ENVS, dtype=np.float32))
    with pytest.raises(TypeError, match="must be boolean"):
        store.add(_step(wrong_kind))
    missing_field = ReplayStep(
        observations={"other": row["obs"]},
        next_observations={"vec": row["next_obs"]},
        actions=row["action"],
        rewards=row["reward"],
        terminated=row["terminated"],
        truncated=row["truncated"],
    )
    with pytest.raises(ValueError, match="fields must match the layout"):
        store.add(missing_field)

    assert store.rows_written == 1
    np.testing.assert_array_equal(store.array("reward"), before)


def test_ring_overwrites_oldest_row_and_reports_evictions() -> None:
    store = TypedReplayStore(_layout(capacity=3))
    rng = np.random.default_rng(1)
    rows = [_row(rng) for _ in range(5)]
    for index, row in enumerate(rows):
        row["reward"] = np.full(N_ENVS, float(index), dtype=np.float32)
        store.add(_step(row))

    assert store.rows_written == 5
    assert store.evicted_rows == 2
    assert store.size == 3
    assert store.position == 2
    # Slots hold rows 3, 4, 2 in ring order: the two oldest rows were overwritten.
    np.testing.assert_array_equal(store.array("reward")[:, 0], [3.0, 4.0, 2.0])


def test_sample_draws_only_filled_slots() -> None:
    store = TypedReplayStore(_layout(capacity=5))
    with pytest.raises(RuntimeError, match="empty replay store"):
        store.sample(4, np.random.RandomState(0))
    rng = np.random.default_rng(2)
    for _ in range(2):
        store.add(_step(_row(rng)))
    for seed in range(20):
        sample = store.sample(16, np.random.RandomState(seed))
        assert int(sample.slot_indices.max()) < 2
        assert int(sample.env_indices.max()) < N_ENVS
    with pytest.raises(ValueError, match="batch_size must be positive"):
        store.sample(0, np.random.RandomState(0))


def _sb3_buffer(capacity: int) -> ReplayBuffer:
    """Return an SB3 buffer that holds ``capacity`` rows.

    SB3 takes ``buffer_size`` in transitions and stores ``buffer_size // n_envs`` rows,
    so the transition count is ``capacity * N_ENVS``.
    """
    observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
    action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)
    return ReplayBuffer(
        capacity * N_ENVS, observation_space, action_space, device="cpu", n_envs=N_ENVS
    )


@pytest.mark.parametrize("n_rows", [3, 5, 12])
def test_ring_and_samples_match_stable_baselines_replay_buffer(n_rows: int) -> None:
    """Partly filled, exactly full and wrapped rings give the same rows and samples as SB3."""
    capacity = 5
    store = TypedReplayStore(_layout(capacity))
    oracle = _sb3_buffer(capacity)
    rng = np.random.default_rng(11)
    for _ in range(n_rows):
        row = _row(rng)
        store.add(_step(row))
        infos = [{"TimeLimit.truncated": bool(flag)} for flag in row["truncated"]]
        oracle.add(
            row["obs"],
            row["next_obs"],
            row["action"],
            row["reward"],
            row["terminated"] | row["truncated"],
            infos,
        )

    np.testing.assert_array_equal(store.array("obs/vec"), oracle.observations)
    np.testing.assert_array_equal(store.array("next_obs/vec"), oracle.next_observations)
    np.testing.assert_array_equal(store.array("action"), oracle.actions)
    np.testing.assert_array_equal(store.array("reward"), oracle.rewards)
    # SB3 bootstraps from dones with timeouts removed. That equals the stored terminated flag.
    sb3_bootstrap = (oracle.dones * (1.0 - oracle.timeouts)) > 0.5
    np.testing.assert_array_equal(store.array("terminated"), sb3_bootstrap)

    for seed in (0, 1, 7):
        np.random.seed(seed)
        expected = oracle.sample(6)
        got = store.sample(6, np.random.RandomState(seed))
        np.testing.assert_array_equal(got.observations["vec"], expected.observations.cpu().numpy())
        np.testing.assert_array_equal(got.actions, expected.actions.cpu().numpy())
        np.testing.assert_array_equal(
            got.next_observations["vec"], expected.next_observations.cpu().numpy()
        )
        np.testing.assert_array_equal(got.rewards, expected.rewards.cpu().numpy().reshape(-1))
        np.testing.assert_array_equal(
            got.terminated, expected.dones.cpu().numpy().reshape(-1) > 0.5
        )


def test_sampled_bootstrap_flag_excludes_time_limit_truncation() -> None:
    store = TypedReplayStore(_layout(capacity=2))
    row = _row(np.random.default_rng(3))
    row["terminated"] = np.array([False, False])
    row["truncated"] = np.array([True, True])
    store.add(_step(row))
    sample = store.sample(8, np.random.RandomState(4))
    assert not sample.terminated.any()


def test_state_round_trip_restores_ring_and_samples() -> None:
    layout = _layout(capacity=4)
    source = TypedReplayStore(layout)
    rng = np.random.default_rng(5)
    for _ in range(6):
        source.add(_step(_row(rng)))

    restored = TypedReplayStore(layout)
    restored.load_state_dict(source.state_dict())
    assert restored.rows_written == source.rows_written
    assert restored.position == source.position
    np.testing.assert_array_equal(restored.array("reward"), source.array("reward"))
    a = source.sample(10, np.random.RandomState(9))
    b = restored.sample(10, np.random.RandomState(9))
    np.testing.assert_array_equal(a.slot_indices, b.slot_indices)
    np.testing.assert_array_equal(a.rewards, b.rewards)


def test_load_state_rejects_mismatched_state_without_mutation() -> None:
    store = TypedReplayStore(_layout(capacity=4))
    store.add(_step(_row(np.random.default_rng(6))))
    before = store.array("reward").copy()

    other = TypedReplayStore(_layout(capacity=5)).state_dict()
    with pytest.raises(ValueError, match="layout does not match"):
        store.load_state_dict(other)

    state = store.state_dict()
    state["position"] = 4
    with pytest.raises(ValueError, match="outside the layout"):
        store.load_state_dict(state)

    state = store.state_dict()
    state["position"] = 3
    with pytest.raises(ValueError, match="position equal to rows_written"):
        store.load_state_dict(state)

    state = store.state_dict()
    state["arrays"]["reward"] = np.zeros((4, N_ENVS + 1), dtype=np.float32)
    with pytest.raises(ValueError, match="must be"):
        store.load_state_dict(state)
    np.testing.assert_array_equal(store.array("reward"), before)
