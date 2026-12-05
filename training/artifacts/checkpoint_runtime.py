"""Capture and restore the mutable runtime around an SB3 rollout boundary."""

from __future__ import annotations

import copy
import hashlib
import pickle
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from artifacts.atomic import write_bytes_atomic

RUNTIME_STATE_SCHEMA = "sb3-training-runtime-v1"


def capture_training_runtime(model: Any, callback_root: Any | None = None) -> dict[str, Any]:
    """Capture RNG streams, current rollout observations, and each environment state.

    Args:
        model: Training model whose resumable state is captured or restored.
        callback_root: Rebuilt callback tree receiving the saved state.

    Returns:
        The validated metadata required by the caller.
    """
    env = model.get_env()
    if env is None:
        raise ValueError("a resumable checkpoint requires an attached vector environment")
    if not hasattr(env, "envs"):
        raise ValueError("exact training continuation requires a serial vector environment")
    env_states = [
        env.env_method("checkpoint_state", indices=index)[0] for index in range(env.num_envs)
    ]
    return {
        "schema": RUNTIME_STATE_SCHEMA,
        "num_timesteps": int(model.num_timesteps),
        "device": str(model.device),
        "last_obs": copy.deepcopy(model._last_obs),
        "last_episode_starts": copy.deepcopy(model._last_episode_starts),
        "environment_states": env_states,
        "callback_states": capture_callback_states(callback_root),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else [],
        },
    }


def restore_training_runtime(model: Any, state: Mapping[str, Any]) -> None:
    """Restore captured runtime into the identically configured loaded model and env.

    Args:
        model: Training model whose resumable state is captured or restored.
        state: Previously captured state restored into the runtime object.
    """
    if state.get("schema") != RUNTIME_STATE_SCHEMA:
        raise ValueError("unsupported SB3 training runtime state schema")
    env = model.get_env()
    if env is None:
        raise ValueError("cannot restore a training runtime without an attached vector environment")
    if not hasattr(env, "envs"):
        raise ValueError("exact training continuation requires a serial vector environment")
    env_states = state.get("environment_states")
    if not isinstance(env_states, list) or len(env_states) != int(env.num_envs):
        raise ValueError(
            "checkpoint vector environment count differs from the prepared environment"
        )
    last_obs = state.get("last_obs")
    last_episode_starts = state.get("last_episode_starts")
    rng = state.get("rng")
    if last_obs is None or last_episode_starts is None or not isinstance(rng, Mapping):
        raise ValueError("checkpoint runtime is missing rollout or RNG state")
    if int(state.get("num_timesteps", -1)) != int(model.num_timesteps):
        raise ValueError("checkpoint runtime timestep differs from the SB3 model checkpoint")
    if state.get("device") != str(model.device):
        raise ValueError("checkpoint training device differs from the loaded SB3 model")
    callback_states = state.get("callback_states")
    if not isinstance(callback_states, list):
        raise ValueError("checkpoint runtime is missing callback states")
    cuda_states = rng.get("torch_cuda", [])
    if cuda_states and (
        not torch.cuda.is_available() or len(cuda_states) != torch.cuda.device_count()
    ):
        raise ValueError("checkpoint CUDA RNG state does not match the available CUDA devices")
    for index, env_state in enumerate(env_states):
        env.env_method("restore_checkpoint_state", env_state, indices=index)
    model._last_obs = copy.deepcopy(last_obs)
    model._last_episode_starts = copy.deepcopy(last_episode_starts)
    if callback_states:
        model._pending_training_callback_states = callback_states
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def training_runtime_path(checkpoint_path: Path) -> Path:
    """Return the sidecar path for a resumable SB3 checkpoint.

    Args:
        checkpoint_path: Checkpoint archive associated with the receipt.

    Returns:
        The result required by the caller.
    """
    return Path(f"{checkpoint_path}.runtime")


def write_training_runtime(model: Any, path: Path) -> str:
    """Atomically persist runtime state and return its SHA-256 digest.

    Args:
        model: Training model whose resumable state is captured or restored.
        path: File path read or updated by this operation.

    Returns:
        The resulting text value.
    """
    payload = serialize_training_runtime(model)
    write_training_runtime_payload(path, payload)
    return hashlib.sha256(payload).hexdigest()


def serialize_training_runtime(model: Any, callback_root: Any | None = None) -> bytes:
    """Serialize one immutable snapshot for writing beside multiple checkpoint aliases.

    Args:
        model: Training model whose resumable state is captured or restored.
        callback_root: Rebuilt callback tree receiving the saved state.

    Returns:
        The result required by the caller.
    """
    return pickle.dumps(
        capture_training_runtime(model, callback_root), protocol=pickle.HIGHEST_PROTOCOL
    )


def capture_callback_states(callback_root: Any | None) -> list[dict[str, Any]]:
    """Capture callback-owned state without model, environment, or code references.

    Args:
        callback_root: Rebuilt callback tree receiving the saved state.

    Returns:
        The validated records produced by the operation.
    """
    if callback_root is None:
        return []
    states: list[dict[str, Any]] = []
    callbacks = (
        callback_root
        if isinstance(callback_root, list)
        else getattr(callback_root, "callbacks", [callback_root])
    )
    for index, callback in enumerate(callbacks):
        if isinstance(callback, TrainingRuntimeRestoreCallback):
            continue
        values: dict[str, Any] = {}
        for key, value in vars(callback).items():
            if key in {"model", "training_env", "logger", "locals", "globals", "parent"}:
                continue
            if callable(value):
                continue
            try:
                values[key] = copy.deepcopy(value)
            except Exception as exc:
                raise TypeError(
                    f"training callback state cannot be checkpointed: {type(callback).__name__}.{key}"
                ) from exc
        states.append(
            {
                "index": index,
                "class": f"{type(callback).__module__}.{type(callback).__qualname__}",
                "values": values,
            }
        )
    return states


def restore_callback_states(callback_root: Any, states: list[dict[str, Any]]) -> None:
    """Apply callback state only when the rebuilt callback tree matches its snapshot.

    Args:
        callback_root: Rebuilt callback tree receiving the saved state.
        states: Saved callback state records restored at training start.
    """
    callbacks = (
        callback_root
        if isinstance(callback_root, list)
        else getattr(callback_root, "callbacks", [callback_root])
    )
    callbacks = [
        callback
        for callback in callbacks
        if not isinstance(callback, TrainingRuntimeRestoreCallback)
    ]
    if len(callbacks) != len(states):
        raise ValueError("checkpoint callback count differs from the rebuilt training callbacks")
    for index, (callback, state) in enumerate(zip(callbacks, states, strict=True)):
        class_name = f"{type(callback).__module__}.{type(callback).__qualname__}"
        if state.get("index") != index or state.get("class") != class_name:
            raise ValueError("checkpoint callback order or type differs from the rebuilt callbacks")
        values = state.get("values")
        if not isinstance(values, Mapping):
            raise ValueError("checkpoint callback state has no values mapping")
        for key, value in values.items():
            setattr(callback, str(key), copy.deepcopy(value))


class TrainingRuntimeRestoreCallback(BaseCallback):
    """Restore callback-local state after rebuilt callbacks run their start hooks."""

    def __init__(self, states: list[dict[str, Any]], callback_root: Any) -> None:
        """Store callback snapshots and the rebuilt callback tree to restore.

        Args:
            states: Saved callback state records restored at training start.
            callback_root: Rebuilt callback tree receiving the saved state.
        """
        super().__init__(verbose=0)
        self.states = states
        self.callback_root = callback_root

    def _on_training_start(self) -> None:
        """Restore callback-local values after callbacks initialize."""
        restore_callback_states(self.callback_root, self.states)

    def _on_step(self) -> bool:
        """Continue training after the one-time callback restoration.

        Returns:
            A validity flag and a concise explanation.
        """
        return True


def callbacks_with_restored_runtime(callbacks: Any, model: Any) -> Any:
    """Append a final training-start hook when a checkpoint carries callback state.

    Args:
        callbacks: Rebuilt training callbacks to wrap when state is pending.
        model: Training model whose resumable state is captured or restored.

    Returns:
        The result required by the caller.
    """
    states = getattr(model, "_pending_training_callback_states", None)
    if not states:
        model._checkpoint_callback_root = callbacks
        return callbacks
    if isinstance(callbacks, list):
        callback_root = [*callbacks]
    elif isinstance(callbacks, CallbackList):
        callback_root = [*callbacks.callbacks]
    else:
        callback_root = [callbacks]
    restore_callback = TrainingRuntimeRestoreCallback(states, callback_root)
    callback_root.append(restore_callback)
    delattr(model, "_pending_training_callback_states")
    model._checkpoint_callback_root = callback_root
    return callback_root


def write_training_runtime_payload(path: Path, payload: bytes) -> None:
    """Atomically write an already captured runtime payload.

    Args:
        path: File path read or updated by this operation.
        payload: payload value used by write training runtime payload.
    """
    write_bytes_atomic(path, payload)


def load_training_runtime(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Load a runtime sidecar only when its exact registered digest matches.

    Args:
        path: File path read or updated by this operation.
        expected_sha256: expected_sha256 value used by load training runtime.

    Returns:
        The validated metadata required by the caller.
    """
    payload = Path(path).read_bytes()
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError("checkpoint runtime content differs from its receipt")
    state = pickle.loads(payload)
    if not isinstance(state, dict) or state.get("schema") != RUNTIME_STATE_SCHEMA:
        raise ValueError("checkpoint runtime payload has an unsupported schema")
    return state


__all__ = [
    "capture_training_runtime",
    "callbacks_with_restored_runtime",
    "restore_callback_states",
    "load_training_runtime",
    "restore_training_runtime",
    "serialize_training_runtime",
    "training_runtime_path",
    "write_training_runtime",
    "write_training_runtime_payload",
]
