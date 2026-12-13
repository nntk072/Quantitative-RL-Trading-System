"""SAC replay state is saved as named arrays: no pickle, and malformed snapshots are refused."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from learning.rl.resume import (
    RESUME_STATE_SCHEMA,
    capture_resume_state,
    restore_resume_state,
)
from tests.unit.learning.learner_contract_support import ContractEnv, sac_model


def _trained_state() -> tuple[Any, dict[str, Any]]:
    env = ContractEnv()
    model = sac_model(seed=3, env=env)
    model.learn(total_timesteps=30)
    return model, capture_resume_state(model, env_state=None)


def test_replay_state_is_a_plain_array_snapshot_not_pickled_bytes() -> None:
    _model, state = _trained_state()
    replay = state["replay_buffer"]

    assert state["schema"] == RESUME_STATE_SCHEMA == "learner-exact-resume-v2"
    assert isinstance(replay, dict)
    assert replay["schema"] == "sac-replay-arrays-v1"
    assert all(isinstance(value, np.ndarray) for value in replay["arrays"].values())


def test_restored_replay_contents_equal_the_captured_ones() -> None:
    model, state = _trained_state()
    fresh = sac_model(seed=99, env=ContractEnv())
    restore_resume_state(fresh, copy.deepcopy(state))

    assert fresh.replay_buffer is not None and model.replay_buffer is not None
    assert fresh.replay_buffer.pos == model.replay_buffer.pos
    assert fresh.replay_buffer.full == model.replay_buffer.full
    np.testing.assert_array_equal(
        fresh.replay_buffer.observations, model.replay_buffer.observations
    )
    np.testing.assert_array_equal(fresh.replay_buffer.actions, model.replay_buffer.actions)


def test_a_pickled_bytes_replay_payload_is_refused() -> None:
    _model, state = _trained_state()
    state["replay_buffer"] = b"\x80\x04not-a-snapshot"
    fresh = sac_model(seed=99, env=ContractEnv())

    with pytest.raises(ValueError, match="not an array snapshot"):
        restore_resume_state(fresh, state)


def test_a_replay_snapshot_with_the_wrong_shape_is_refused() -> None:
    _model, state = _trained_state()
    state["replay_buffer"]["arrays"]["observations"] = np.zeros((2, 1, 1), dtype=np.float32)
    fresh = sac_model(seed=99, env=ContractEnv())

    with pytest.raises(ValueError, match="wrong shape or dtype"):
        restore_resume_state(fresh, state)


def test_a_replay_snapshot_with_a_missing_array_is_refused() -> None:
    _model, state = _trained_state()
    del state["replay_buffer"]["arrays"]["rewards"]
    fresh = sac_model(seed=99, env=ContractEnv())

    with pytest.raises(ValueError, match="do not match the model"):
        restore_resume_state(fresh, state)


def test_the_previous_pickled_schema_is_refused() -> None:
    _model, state = _trained_state()
    state["schema"] = "learner-exact-resume-v1"
    fresh = sac_model(seed=99, env=ContractEnv())

    with pytest.raises(ValueError, match="unsupported resume state schema"):
        restore_resume_state(fresh, state)
