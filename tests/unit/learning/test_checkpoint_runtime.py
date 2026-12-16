from __future__ import annotations

import hashlib
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from learning.rl.checkpoint_runtime import (
    TrainingRuntimeRestoreCallback,
    callbacks_with_restored_runtime,
    capture_callback_states,
    capture_training_runtime,
    restore_callback_states,
    restore_training_runtime,
)


class _CheckpointEnv:
    def __init__(self) -> None:
        self.value = 0

    def checkpoint_state(self) -> dict[str, int]:
        return {"value": self.value}

    def restore_checkpoint_state(self, state: dict[str, int]) -> None:
        self.value = state["value"]


class _VectorEnv:
    def __init__(self, envs: list[_CheckpointEnv]) -> None:
        self.envs = envs
        self.num_envs = len(envs)

    def env_method(self, method_name: str, *args: Any, indices: int) -> list[Any]:
        return [getattr(self.envs[indices], method_name)(*args)]


class _Model:
    def __init__(self, env: _VectorEnv) -> None:
        self.env = env
        self.num_timesteps = 128
        self.device = "cpu"
        self._last_obs: dict[str, np.ndarray[Any, Any]] | None = {"x": np.array([1.0])}
        self._last_episode_starts: np.ndarray[Any, Any] | None = np.array([False])

    def get_env(self) -> _VectorEnv:
        return self.env


class _StatefulCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.rollouts = 0

    def _on_training_start(self) -> None:
        self.rollouts = 0

    def _on_step(self) -> bool:
        return True


def test_training_runtime_restores_environment_observation_and_random_streams() -> None:
    env = _CheckpointEnv()
    env.value = 19
    model = _Model(_VectorEnv([env]))
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)

    state = capture_training_runtime(model)
    expected_random = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    env.value = -1
    model._last_obs = None
    model._last_episode_starts = None
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    restore_training_runtime(model, state)

    assert env.value == 19
    np.testing.assert_array_equal(model._last_obs["x"], np.array([1.0]))  # type: ignore[index]
    np.testing.assert_array_equal(model._last_episode_starts, np.array([False]))
    assert random.random() == expected_random
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(3), expected_torch)


def test_training_runtime_refuses_vector_environment_count_mismatch() -> None:
    state = capture_training_runtime(_Model(_VectorEnv([_CheckpointEnv()])))
    model = _Model(_VectorEnv([_CheckpointEnv(), _CheckpointEnv()]))

    with pytest.raises(ValueError, match="environment count"):
        restore_training_runtime(model, state)


def test_training_runtime_refuses_a_different_training_device() -> None:
    state = capture_training_runtime(_Model(_VectorEnv([_CheckpointEnv()])))
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    model.device = "cuda:0"

    with pytest.raises(ValueError, match="device differs"):
        restore_training_runtime(model, state)


def test_training_callback_runtime_restores_after_callback_start_hooks() -> None:
    callback = _StatefulCallback()
    callback.rollouts = 7
    states = capture_callback_states(CallbackList([callback]))
    callback.rollouts = 99
    callbacks: list[BaseCallback] = [callback]
    restore = TrainingRuntimeRestoreCallback(states, callbacks)
    callbacks.append(restore)
    callback_list = CallbackList(callbacks)
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    callback_list.init_callback(model)  # type: ignore[arg-type]
    callback_list.on_training_start({}, {})

    assert callback.rollouts == 7


def test_runtime_capture_requires_attached_serial_environment() -> None:
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    dynamic_model: Any = model
    dynamic_model.env = None
    with pytest.raises(ValueError, match="attached vector environment"):
        capture_training_runtime(dynamic_model)

    dynamic_model.env = type("SubprocessEnv", (), {"num_envs": 1})()
    with pytest.raises(ValueError, match="serial vector environment"):
        capture_training_runtime(dynamic_model)


def test_runtime_restore_rejects_schema_environment_and_missing_state() -> None:
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    valid = capture_training_runtime(model)
    dynamic_model: Any = model
    with pytest.raises(ValueError, match="unsupported.*schema"):
        restore_training_runtime(model, {**valid, "schema": "unknown"})

    dynamic_model.env = None
    with pytest.raises(ValueError, match="without an attached"):
        restore_training_runtime(dynamic_model, valid)
    dynamic_model.env = type("SubprocessEnv", (), {"num_envs": 1})()
    with pytest.raises(ValueError, match="serial vector environment"):
        restore_training_runtime(dynamic_model, valid)


def test_runtime_restore_rejects_incomplete_observation_and_callback_state() -> None:
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    valid = capture_training_runtime(model)
    invalid_states = [
        {**valid, "last_obs": None},
        {**valid, "num_timesteps": valid["num_timesteps"] + 1},
        {**valid, "callback_states": None},
    ]
    expected = ("rollout or RNG", "timestep differs", "callback states")
    for state, message in zip(invalid_states, expected, strict=True):
        with pytest.raises(ValueError, match=message):
            restore_training_runtime(model, state)


def test_callback_restore_requires_the_registered_order_and_state_mapping() -> None:
    class OtherCallback(_StatefulCallback):
        pass

    first = _StatefulCallback()
    second = OtherCallback()
    good = capture_callback_states([first, second])

    with pytest.raises(ValueError, match="callback count"):
        restore_callback_states([first], good)
    with pytest.raises(ValueError, match="order or type"):
        restore_callback_states([second, first], good)
    with pytest.raises(ValueError, match="no values mapping"):
        restore_callback_states([first, second], [{**good[0], "values": None}, good[1]])


def test_callback_capture_skips_runtime_wrapper_and_preserves_no_pending_wrapper() -> None:
    callback = _StatefulCallback()
    state = capture_callback_states(TrainingRuntimeRestoreCallback([], [callback]))
    assert state == []

    model = _Model(_VectorEnv([_CheckpointEnv()]))
    callbacks = [callback]
    assert callbacks_with_restored_runtime(callbacks, model) is callbacks
    dynamic_model: Any = model
    assert dynamic_model._checkpoint_callback_root is callbacks


def test_pending_callback_state_is_attached_after_rebuilding_callbacks() -> None:
    callback = _StatefulCallback()
    model = _Model(_VectorEnv([_CheckpointEnv()]))
    dynamic_model: Any = model
    dynamic_model._pending_training_callback_states = capture_callback_states([callback])

    restored = callbacks_with_restored_runtime(CallbackList([callback]), model)

    assert isinstance(restored, list)
    assert restored[0] is callback
    assert isinstance(restored[-1], TrainingRuntimeRestoreCallback)
    assert not hasattr(model, "_pending_training_callback_states")


def test_runtime_sidecar_load_requires_exact_digest_and_schema(tmp_path: Path) -> None:
    import json

    from learning.rl.checkpoint_runtime import (
        _JSON_PAYLOAD_SCHEMA,
        RUNTIME_STATE_SCHEMA,
        load_training_runtime,
        write_training_runtime_payload,
    )

    path = tmp_path / "checkpoint.runtime"
    payload = json.dumps(
        {"__qrl_payload_schema__": _JSON_PAYLOAD_SCHEMA, "state": {"schema": RUNTIME_STATE_SCHEMA}}
    ).encode("utf-8")
    write_training_runtime_payload(path, payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert load_training_runtime(path, expected_sha256=digest) == {"schema": RUNTIME_STATE_SCHEMA}
    with pytest.raises(ValueError, match="content differs"):
        load_training_runtime(path, expected_sha256="0" * 64)
    path.write_bytes(
        json.dumps(
            {"__qrl_payload_schema__": _JSON_PAYLOAD_SCHEMA, "state": {"schema": "invalid"}}
        ).encode("utf-8")
    )
    invalid_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="unsupported schema"):
        load_training_runtime(path, expected_sha256=invalid_digest)
    # Raw pickle payloads must be rejected even if their digest matches.
    pickle_payload = pickle.dumps({"schema": RUNTIME_STATE_SCHEMA})
    path.write_bytes(pickle_payload)
    pickle_digest = hashlib.sha256(pickle_payload).hexdigest()
    with pytest.raises(ValueError, match="unsupported schema"):
        load_training_runtime(path, expected_sha256=pickle_digest)


def test_runtime_value_json_codec_covers_tagged_types_and_write_runtime(tmp_path: Path) -> None:
    from learning.rl.checkpoint_runtime import (
        _decode_runtime_value,
        _encode_runtime_value,
        write_training_runtime,
    )

    sample = {
        "tags": {"a", "b"},
        "path": Path("/tmp/example"),
        "raw": b"abc",
        "scalar": np.float32(1.5),
    }
    decoded = _decode_runtime_value(_encode_runtime_value(sample))
    assert decoded["tags"] == {"a", "b"}
    assert decoded["path"] == Path("/tmp/example")
    assert decoded["raw"] == b"abc"
    assert decoded["scalar"] == pytest.approx(1.5)
    with pytest.raises(TypeError, match="unsupported runtime state type"):
        _encode_runtime_value(object())

    model = _Model(_VectorEnv([_CheckpointEnv()]))
    out = tmp_path / "checkpoint.runtime"
    digest = write_training_runtime(model, out)
    assert out.exists()
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest()
