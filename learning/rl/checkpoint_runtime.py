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
    """Capture the state needed to resume training exactly at a rollout boundary.

    The captured state covers the model timestep, device, the current observation and episode
    starts, each environment's ``checkpoint_state``, callback state, and the Python, NumPy, and
    Torch (CPU and every CUDA device) RNG streams. Arrays and tensors are copied, so later training
    does not change the returned dict.

    Args:
        model: Training model with an attached serial vector environment.
        callback_root: Callback tree whose picklable attributes are captured. ``None`` captures no
            callback state.

    Returns:
        Dict with keys ``schema``, ``num_timesteps``, ``device``, ``last_obs``,
        ``last_episode_starts``, ``environment_states``, ``callback_states``, and ``rng``.

    Raises:
        ValueError: If the model has no attached environment, or the environment is not a serial
            vector environment (it has no ``envs`` attribute).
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
    """Restore a captured runtime into a freshly loaded model and its prepared environment.

    Restores the environment states, the current observation and episode starts, and the RNG
    streams. Callback states are not applied here. A non-empty list is stored on the model as
    ``_pending_training_callback_states`` for ``callbacks_with_restored_runtime`` to consume.

    Args:
        model: Freshly loaded model, configured identically to the one that was captured.
        state: Mapping returned by ``capture_training_runtime`` or ``load_training_runtime``.

    Raises:
        ValueError: If the schema is unsupported, the model has no environment or it is not
            serial, the environment count or device differs, the timestep differs from the SB3
            checkpoint, the rollout or RNG state is missing, the callback state is not a list, or
            the captured CUDA RNG does not match the available devices.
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
    """Return the runtime sidecar path for a resumable SB3 checkpoint.

    Args:
        checkpoint_path: Checkpoint archive the sidecar belongs to.

    Returns:
        ``checkpoint_path`` with ``.runtime`` appended.
    """
    return Path(f"{checkpoint_path}.runtime")


def write_training_runtime(model: Any, path: Path) -> str:
    """Capture the model's runtime, write it atomically to ``path``, and return its digest.

    No callback state is captured on this path because no callback tree is passed. Use
    ``serialize_training_runtime`` with a callback root when callback state must be kept.

    Args:
        model: Training model with an attached serial vector environment.
        path: Destination file for the pickled runtime payload.

    Returns:
        SHA-256 hex digest of the written payload bytes.
    """
    payload = serialize_training_runtime(model)
    write_training_runtime_payload(path, payload)
    return hashlib.sha256(payload).hexdigest()


def serialize_training_runtime(model: Any, callback_root: Any | None = None) -> bytes:
    """Serialize one runtime snapshot so it can be written beside several checkpoint aliases.

    Args:
        model: Training model with an attached serial vector environment.
        callback_root: Callback tree whose picklable attributes are captured, or ``None``.

    Returns:
        Pickle bytes, using the highest pickle protocol, of ``capture_training_runtime``.
    """
    return pickle.dumps(
        capture_training_runtime(model, callback_root), protocol=pickle.HIGHEST_PROTOCOL
    )


def capture_callback_states(callback_root: Any | None) -> list[dict[str, Any]]:
    """Capture each callback's instance attributes, leaving out references to the training objects.

    Skips ``TrainingRuntimeRestoreCallback`` instances, and skips the attributes ``model``,
    ``training_env``, ``logger``, ``locals``, ``globals``, and ``parent``. Callable attributes are
    skipped too. Every other attribute is deep-copied. The ``index`` of each record is the callback's
    position in the full callback list.

    Args:
        callback_root: A list of callbacks, an object with a ``callbacks`` attribute such as
            ``CallbackList``, a single callback, or ``None``.

    Returns:
        One record per captured callback, each a dict with ``index``, ``class`` (the fully
        qualified class name), and ``values``. Empty when ``callback_root`` is ``None``.

    Raises:
        TypeError: If an attribute cannot be deep-copied. The message names the callback class and
            attribute.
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
    """Apply captured callback state, but only when the rebuilt callbacks match the snapshot.

    Restore callbacks are excluded from the comparison. Each rebuilt callback must have the
    recorded position and fully qualified class name. Each captured value is deep-copied onto
    the callback with ``setattr``.

    Args:
        callback_root: Rebuilt callbacks, in the same accepted forms as ``capture_callback_states``.
        states: Records produced by ``capture_callback_states``.

    Raises:
        ValueError: If the callback count differs, a callback's position or class differs, or a
            record has no ``values`` mapping.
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
    """Restore callback-local state after rebuilt callbacks run their start hooks.

    The callback is appended after the rebuilt callbacks by ``callbacks_with_restored_runtime``.
    Its ``_on_training_start`` hook runs after theirs, so the restored values are the last word.
    """

    def __init__(self, states: list[dict[str, Any]], callback_root: Any) -> None:
        """Store the captured callback records and the rebuilt callbacks they apply to.

        Args:
            states: Records produced by ``capture_callback_states``.
            callback_root: Rebuilt callbacks that receive the records.
        """
        super().__init__(verbose=0)
        self.states = states
        self.callback_root = callback_root

    def _on_training_start(self) -> None:
        """Apply the captured callback state through ``restore_callback_states``.

        Raises:
            ValueError: Propagated from ``restore_callback_states`` when the rebuilt callbacks do
                not match the snapshot.
        """
        restore_callback_states(self.callback_root, self.states)

    def _on_step(self) -> bool:
        """Let training continue after the one-time restore.

        Returns:
            Always True, so this callback never stops training.
        """
        return True


def callbacks_with_restored_runtime(callbacks: Any, model: Any) -> Any:
    """Return the training callbacks, with a restore callback appended when state is pending.

    When ``model`` holds no pending callback state, ``callbacks`` is returned unchanged. Otherwise
    a new list is built from the callbacks, with a ``TrainingRuntimeRestoreCallback`` appended and
    the pending state removed from ``model``. A ``CallbackList`` is unwrapped into a plain list.
    In both cases ``model._checkpoint_callback_root`` is set to the callback root.

    Args:
        callbacks: Training callbacks: a list, a ``CallbackList``, or a single callback.
        model: Model that may hold ``_pending_training_callback_states``. Modified in place.

    Returns:
        The callbacks to train with: ``callbacks`` itself when no state is pending, otherwise a
        new list that ends with the restore callback.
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
    """Write an already serialized runtime payload to ``path`` atomically.

    Args:
        path: Destination file.
        payload: Bytes produced by ``serialize_training_runtime``.
    """
    write_bytes_atomic(path, payload)


def load_training_runtime(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Load a runtime sidecar, but only after its bytes match the registered SHA-256 digest.

    The digest is checked before ``pickle.loads`` runs, so the sidecar is only unpickled when it
    is the exact file the receipt recorded.

    Args:
        path: Runtime sidecar file, as produced by ``training_runtime_path``.
        expected_sha256: SHA-256 hex digest recorded for this sidecar in its checkpoint receipt.

    Returns:
        Runtime state dict as produced by ``capture_training_runtime``.

    Raises:
        ValueError: If the digest does not match, or the unpickled payload is not a dict with the
            expected schema.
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
