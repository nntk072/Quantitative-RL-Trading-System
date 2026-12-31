"""Capture and restore the mutable runtime around an SB3 rollout boundary."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from artifacts.atomic import write_bytes_atomic
from artifacts.checkpoint_resume import copy_checkpoint_artifact
from learning.rl.resume import capture_replay_buffer, restore_replay_buffer

RUNTIME_STATE_SCHEMA = "sb3-training-runtime-v1"
_JSON_PAYLOAD_SCHEMA = "sb3-training-runtime-json-v1"


def collection_steps(model: Any) -> int:
    """Return transitions in one complete SB3 collection cycle.

    Args:
        model: Local model identifier or model being inspected.

    Returns:
        Number of transitions collected in one complete cycle.
    """
    if hasattr(model, "n_steps"):
        steps = int(model.n_steps)
    else:
        frequency = model.train_freq
        if isinstance(frequency, int):
            steps = frequency
        elif getattr(frequency.unit, "value", None) == "step":
            steps = int(frequency.frequency)
        else:
            raise ValueError("resumable off-policy collection requires a step frequency")
    return steps * int(model.n_envs)


def _encode_runtime_value(value: Any) -> Any:
    """Encode Python/NumPy/Torch runtime state values into JSON-safe structures.

    Args:
        value: Arbitrary runtime state value to encode.

    Returns:
        JSON-serializable representation with type tags for non-JSON types.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {"__qrl_type__": "tuple", "items": [_encode_runtime_value(v) for v in value]}
    if isinstance(value, list):
        return [_encode_runtime_value(v) for v in value]
    if isinstance(value, set):
        return {
            "__qrl_type__": "set",
            "items": [_encode_runtime_value(v) for v in sorted(value, key=repr)],
        }
    if isinstance(value, Mapping):
        return {str(k): _encode_runtime_value(v) for k, v in value.items()}
    if isinstance(value, Path):
        return {"__qrl_type__": "path", "value": str(value)}
    if isinstance(value, bytes):
        return {"__qrl_type__": "bytes", "data_b64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return {
            "__qrl_type__": "ndarray",
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().contiguous().numpy()
        return {
            "__qrl_type__": "tensor",
            "dtype": str(value.dtype).removeprefix("torch."),
            "shape": list(value.shape),
            "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    raise TypeError(
        f"unsupported runtime state type for JSON checkpointing: {type(value).__name__}"
    )


def _decode_runtime_value(value: Any) -> Any:
    """Decode tagged JSON structures back into Python/NumPy/Torch runtime state values.

    Args:
        value: Decoded JSON value potentially containing ``__qrl_type__`` tags.

    Returns:
        Restored Python, NumPy, or PyTorch runtime value.
    """
    if isinstance(value, list):
        return [_decode_runtime_value(v) for v in value]
    if not isinstance(value, dict):
        return value
    tag = value.get("__qrl_type__")
    if tag == "tuple":
        return tuple(_decode_runtime_value(v) for v in value["items"])
    if tag == "set":
        return {_decode_runtime_value(v) for v in value["items"]}
    if tag == "path":
        return Path(value["value"])
    if tag == "bytes":
        return base64.b64decode(value["data_b64"])
    if tag == "ndarray":
        raw = base64.b64decode(value["data_b64"])
        return np.frombuffer(raw, dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
    if tag == "tensor":
        raw = base64.b64decode(value["data_b64"])
        np_dtype = getattr(torch, value["dtype"])
        arr = (
            np.frombuffer(
                raw,
                dtype=torch.empty(0, dtype=np_dtype).numpy().dtype,
            )
            .reshape(value["shape"])
            .copy()
        )
        return torch.from_numpy(arr).to(dtype=np_dtype)
    return {k: _decode_runtime_value(v) for k, v in value.items()}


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
    state = {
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
    replay = getattr(model, "replay_buffer", None)
    if replay is not None:
        state["replay_buffer"] = capture_replay_buffer(replay)
        state["last_original_obs"] = copy.deepcopy(getattr(model, "_last_original_obs", None))
    return state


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
    replay = getattr(model, "replay_buffer", None)
    replay_state = state.get("replay_buffer")
    if (replay is None) != (replay_state is None):
        raise ValueError("checkpoint replay buffer does not match the loaded model")
    if replay is not None:
        if not isinstance(replay_state, dict):
            raise ValueError("checkpoint replay state is invalid")
        restore_replay_buffer(replay, replay_state)
        model._last_original_obs = copy.deepcopy(state.get("last_original_obs"))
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
    """Serialize one runtime snapshot as canonical JSON so it can be written safely.

    Args:
        model: Training model with an attached serial vector environment.
        callback_root: Callback tree whose state attributes are captured, or ``None``.

    Returns:
        UTF-8 JSON bytes encoding ``capture_training_runtime``.
    """
    encoded = {
        "__qrl_payload_schema__": _JSON_PAYLOAD_SCHEMA,
        "state": _encode_runtime_value(capture_training_runtime(model, callback_root)),
    }
    return json.dumps(encoded, separators=(",", ":"), allow_nan=True).encode("utf-8")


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


def restore_callback_states(
    callback_root: Any, states: list[dict[str, Any]], *, studio_checkpoint: Path | None = None
) -> None:
    """Apply captured callback state, but only when the rebuilt callbacks match the snapshot.

    Restore callbacks are excluded from the comparison. Each rebuilt callback must have the
    recorded position and fully qualified class name. Each captured value is deep-copied onto
    the callback with ``setattr``.

    Args:
        callback_root: Rebuilt callbacks, in the same accepted forms as ``capture_callback_states``.
        states: Records produced by ``capture_callback_states``.
        studio_checkpoint: Source checkpoint when restoring into a new Studio output.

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
        if (
            studio_checkpoint is not None
            and type(callback).__name__ == "BestCheckpointEvalCallback"
            and values.get("_has_best_checkpoint")
        ):
            digest = values.get("_best_model_sha256")
            if not isinstance(digest, str):
                raise ValueError("checkpoint has no pinned best model")
            copy_checkpoint_artifact(
                Path(f"{studio_checkpoint}.best.zip"),
                Path(f"{callback._best_model_path}.zip"),
                digest,
            )
        for key, value in values.items():
            # A resumed Studio fit owns new output paths and a new checkpoint identity.
            if studio_checkpoint is not None and (
                isinstance(getattr(callback, str(key), None), Path)
                or key in {"checkpoint_identity", "_previous_sample"}
            ):
                continue
            setattr(callback, str(key), copy.deepcopy(value))


class TrainingRuntimeRestoreCallback(BaseCallback):
    """Restore callback-local state after rebuilt callbacks run their start hooks.

    The callback is appended after the rebuilt callbacks by ``callbacks_with_restored_runtime``.
    Its ``_on_training_start`` hook runs after theirs, so the restored values are the last word.
    """

    def __init__(
        self,
        states: list[dict[str, Any]],
        callback_root: Any,
        *,
        studio_checkpoint: Path | None = None,
    ) -> None:
        """Store the captured callback records and the rebuilt callbacks they apply to.

        Args:
            states: Records produced by ``capture_callback_states``.
            callback_root: Rebuilt callbacks that receive the records.
            studio_checkpoint: Source checkpoint for a registered resume, when applicable.
        """
        super().__init__(verbose=0)
        self.states = states
        self.callback_root = callback_root
        self.studio_checkpoint = studio_checkpoint

    def _on_training_start(self) -> None:
        """Apply the captured callback state through ``restore_callback_states``.

        Raises:
            ValueError: Propagated from ``restore_callback_states`` when the rebuilt callbacks do
                not match the snapshot.
        """
        restore_callback_states(
            self.callback_root, self.states, studio_checkpoint=self.studio_checkpoint
        )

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
    studio_path = getattr(model, "_studio_resume_checkpoint", None)
    restore_callback = TrainingRuntimeRestoreCallback(
        states, callback_root, studio_checkpoint=Path(studio_path) if studio_path else None
    )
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
    """Load a JSON runtime sidecar after verifying its SHA-256 digest.

    Args:
        path: Runtime sidecar file, as produced by ``training_runtime_path``.
        expected_sha256: SHA-256 hex digest recorded for this sidecar in its checkpoint receipt.

    Returns:
        Runtime state dict as produced by ``capture_training_runtime``.

    Raises:
        ValueError: If the digest does not match, or the decoded payload is not a dict with the
            expected schema.
    """
    payload = Path(path).read_bytes()
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError("checkpoint runtime content differs from its receipt")
    try:
        raw = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("checkpoint runtime payload has an unsupported schema") from exc
    if not isinstance(raw, dict) or raw.get("__qrl_payload_schema__") != _JSON_PAYLOAD_SCHEMA:
        raise ValueError("checkpoint runtime payload has an unsupported schema")
    state = _decode_runtime_value(raw.get("state"))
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
