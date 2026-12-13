"""Preallocated, typed rollout storage with explicit episode boundaries.

A rollout is stored as ``[time, env, ...]`` arrays allocated once from a
validated :class:`RolloutLayout`. Each collection step writes one row per
environment in environment-index order. Termination and truncation are
separate flags. A terminated transition bootstraps from zero. A truncated
transition bootstraps from the caller-supplied value of its terminal
observation, and neither kind lets advantage propagate into the next episode.

The store fits no statistics and reads no future data. The advantage at step
``t`` depends only on rewards, values and terminal values at steps ``t`` and
later inside the same episode, plus ``last_values`` when the rollout ends
mid-episode. Observations never enter the advantage computation.

This is an offline storage core. The SB3 PPO and SAC collectors do not use it,
and no learning behaviour changes because it exists.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

ROLLOUT_STORE_SCHEMA_VERSION: Final = "rollout-store-v1"
_METADATA_KEY: Final = "metadata_json"
_ARRAY_KEY_PREFIX: Final = "a"
_SUPPORTED_FLOAT_DTYPES: Final = (np.dtype(np.float32), np.dtype(np.float64))


@dataclass(frozen=True, slots=True)
class ArrayField:
    """Trailing shape and dtype of one named per-transition array.

    Attributes:
        shape: Shape of one transition's value, excluding the ``[time, env]`` axes.
        dtype: Stored dtype; must be boolean, integer or floating point.
    """

    shape: tuple[int, ...]
    dtype: np.dtype[Any]

    def __post_init__(self) -> None:
        """Validate the shape and normalise the dtype.

        Raises:
            ValueError: If a dimension is not a positive integer or the dtype is not
                boolean, integer or floating point.
        """
        shape = tuple(self.shape)
        if not all(isinstance(dim, int) and dim >= 1 for dim in shape):
            raise ValueError(f"field shape must be positive integers, got {shape}")
        dtype = np.dtype(self.dtype)
        supported = (
            dtype == np.bool_
            or np.issubdtype(dtype, np.integer)
            or np.issubdtype(dtype, np.floating)
        )
        if not supported:
            raise ValueError(f"unsupported field dtype {dtype}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)


@dataclass(frozen=True, slots=True)
class RolloutLayout:
    """Shape contract of one rollout; fixes every allocation and every row check.

    Attributes:
        n_steps: Collection steps per rollout (the time axis).
        n_envs: Environments written at every step (the env axis).
        action_dim: Length of one executed action vector.
        observations: Named observation fields in declared order. Order fixes
            iteration order and the serialized layout.
        float_dtype: Storage dtype for actions, rewards, values, log-probabilities,
            terminal values, advantages, returns and recurrent states.
        recurrent_dim: Hidden-state length entering each transition, or ``None`` for
            feed-forward policies.
        setup_mask_size: Number of trade-setup categories, or ``None`` when the
            action family has no setup head.
    """

    n_steps: int
    n_envs: int
    action_dim: int
    observations: Mapping[str, ArrayField]
    float_dtype: np.dtype[Any] = np.dtype(np.float32)
    recurrent_dim: int | None = None
    setup_mask_size: int | None = None

    def __post_init__(self) -> None:
        """Validate every dimension and field before any storage is allocated.

        Raises:
            ValueError: If a dimension is not positive, no observation field is declared,
                a name is empty, or the float dtype is unsupported.
        """
        for label, value in (
            ("n_steps", self.n_steps),
            ("n_envs", self.n_envs),
            ("action_dim", self.action_dim),
        ):
            if value < 1:
                raise ValueError(f"{label} must be positive, got {value}")
        for label, optional in (
            ("recurrent_dim", self.recurrent_dim),
            ("setup_mask_size", self.setup_mask_size),
        ):
            if optional is not None and optional < 1:
                raise ValueError(f"{label} must be positive when set, got {optional}")
        if not self.observations:
            raise ValueError("at least one observation field is required")
        if any(not name for name in self.observations):
            raise ValueError("observation field names must be non-empty")
        float_dtype = np.dtype(self.float_dtype)
        if float_dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise ValueError(f"float_dtype must be float32 or float64, got {float_dtype}")
        object.__setattr__(self, "observations", dict(self.observations))
        object.__setattr__(self, "float_dtype", float_dtype)


@dataclass(frozen=True, slots=True)
class RolloutStep:
    """One collection step: one row per environment, in environment-index order.

    Attributes:
        observations: Observation for every layout field, keyed by field name.
        actions: Executed actions, shape ``(n_envs, action_dim)``.
        rewards: Rewards returned by the environment, shape ``(n_envs,)``.
        values: Value estimates at the observation, shape ``(n_envs,)``.
        log_probs: Log-probability of the executed action under the sampling distribution.
        terminated: Episode ended by the environment, shape ``(n_envs,)``.
        truncated: Episode cut by a time limit, shape ``(n_envs,)``.
        episode_starts: Observation is the first of an episode, shape ``(n_envs,)``.
        terminal_observations: Observation after the transition, keyed like
            ``observations``. Only rows that ended are kept; others are zeroed.
        terminal_values: Value of the terminal observation, used only for truncated rows.
        policy_versions: Non-negative policy identity that produced each action.
        recurrent_states: Hidden state entering each transition, or ``None``.
        setup_masks: Boolean eligibility per trade-setup category, or ``None``.
        setup_classes: Trade-setup category named by each action, or ``None``.
    """

    observations: Mapping[str, ArrayLike]
    actions: ArrayLike
    rewards: ArrayLike
    values: ArrayLike
    log_probs: ArrayLike
    terminated: ArrayLike
    truncated: ArrayLike
    episode_starts: ArrayLike
    terminal_observations: Mapping[str, ArrayLike]
    terminal_values: ArrayLike
    policy_versions: ArrayLike
    recurrent_states: ArrayLike | None = None
    setup_masks: ArrayLike | None = None
    setup_classes: ArrayLike | None = None


@dataclass(frozen=True, slots=True)
class RolloutMinibatch:
    """Contiguous copies of selected rollout rows, in the order of ``indices``.

    Attributes:
        indices: Flat time-major row indices ``t * n_envs + env`` of the rows gathered.
        observations: Observation fields gathered per row.
        actions: Executed actions per row.
        log_probs: Sampling log-probabilities per row.
        values: Value estimates per row.
        advantages: Advantages per row.
        returns: Returns per row.
        setup_masks: Setup masks per row, or ``None``.
        setup_classes: Setup classes per row, or ``None``.
        recurrent_states: Recurrent states per row, or ``None``.
    """

    indices: NDArray[np.int64]
    observations: Mapping[str, NDArray[Any]]
    actions: NDArray[Any]
    log_probs: NDArray[Any]
    values: NDArray[Any]
    advantages: NDArray[Any]
    returns: NDArray[Any]
    setup_masks: NDArray[Any] | None
    setup_classes: NDArray[Any] | None
    recurrent_states: NDArray[Any] | None


class TypedRolloutStore:
    """Fixed-capacity rollout storage with per-row validation and atomic writes.

    Rows are written in time order with :meth:`add`. A write validates every
    field first and mutates nothing if any check fails. The store refuses writes
    once full, so a buffer that a learner is reading cannot be overwritten. Call
    :meth:`reset` to start a new rollout.
    """

    def __init__(self, layout: RolloutLayout) -> None:
        """Allocate every array once from the layout.

        Args:
            layout: Shape and dtype contract of the rollout.
        """
        self._layout = layout
        self._arrays: dict[str, NDArray[Any]] = {
            key: np.zeros((layout.n_steps, layout.n_envs, *shape), dtype=dtype)
            for key, shape, dtype in _field_specs(layout)
        }
        self._position = 0
        self._advantages_ready = False

    @property
    def layout(self) -> RolloutLayout:
        """Return the layout this store was allocated from.

        Returns:
            The layout fixed at construction time.
        """
        return self._layout

    @property
    def position(self) -> int:
        """Return the number of rows written since the last reset.

        Returns:
            Count of written rows, from zero to ``n_steps``.
        """
        return self._position

    @property
    def full(self) -> bool:
        """Return whether every time row has been written.

        Returns:
            True when the rollout cannot accept another row.
        """
        return self._position == self._layout.n_steps

    @property
    def advantages_ready(self) -> bool:
        """Return whether advantages and returns match the current rollout.

        Returns:
            True after a successful advantage computation on a full rollout.
        """
        return self._advantages_ready

    def array(self, key: str) -> NDArray[Any]:
        """Return a read-only view of one stored array.

        Args:
            key: Storage key such as ``"reward"`` or ``"observation/<name>"``.

        Returns:
            A non-writeable view with shape ``(n_steps, n_envs, *field_shape)``.

        Raises:
            KeyError: If the key is not a stored array of this layout.
        """
        if key not in self._arrays:
            raise KeyError(f"no stored array named {key!r}")
        view = self._arrays[key].view()
        view.flags.writeable = False
        return view

    def add(self, step: RolloutStep) -> None:
        """Write one collection step as row ``position`` of the rollout.

        Args:
            step: Per-environment data for this step, in environment-index order.

        Raises:
            RuntimeError: If the rollout is already full.
            ValueError: If a field has the wrong shape, a value is not finite, a flag
                combination is invalid, or an episode boundary contradicts the previous row.
            TypeError: If a field has the wrong dtype kind.
        """
        if self.full:
            raise RuntimeError("rollout is full; call reset() before writing")
        rows = self._validated_rows(step)
        for key, value in rows.items():
            self._arrays[key][self._position] = value
        self._position += 1

    def reset(self) -> None:
        """Zero every stored array and return to an empty rollout, deterministically."""
        for array in self._arrays.values():
            array.fill(0)
        self._position = 0
        self._advantages_ready = False

    def compute_returns_and_advantages(
        self,
        last_values: ArrayLike,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute generalised advantages and returns for the full rollout.

        Each step's temporal-difference target uses the next value as follows. It is
        zero when the transition terminated, the stored terminal value when it was
        truncated, the next row's value when the episode continues, and ``last_values``
        for the final row. The recursion is cut at every episode end, so no advantage
        reads data from a later episode.

        Args:
            last_values: Value of the observation after the final row, shape ``(n_envs,)``.
                Used only when the final row did not end its episode.
            gamma: Discount factor in ``[0, 1]``.
            gae_lambda: Trace-decay factor in ``[0, 1]``.

        Raises:
            RuntimeError: If the rollout is not full.
            ValueError: If a factor is outside ``[0, 1]`` or ``last_values`` is malformed.
        """
        if not self.full:
            raise RuntimeError("advantages require a full rollout")
        discount = _unit_interval("gamma", gamma)
        trace = _unit_interval("gae_lambda", gae_lambda)
        float_dtype = self._layout.float_dtype
        bootstrap = _coerce_row(
            "last_values",
            last_values,
            n_envs=self._layout.n_envs,
            tail=(),
            dtype=float_dtype,
        ).astype(np.float64)

        rewards = self._arrays["reward"].astype(np.float64)
        values = self._arrays["value"].astype(np.float64)
        terminal_values = self._arrays["terminal_value"].astype(np.float64)
        terminated = self._arrays["terminated"]
        truncated = self._arrays["truncated"]
        ended = terminated | truncated

        advantages = np.zeros_like(rewards)
        running = np.zeros(self._layout.n_envs, dtype=np.float64)
        for step in reversed(range(self._layout.n_steps)):
            next_values = bootstrap if step == self._layout.n_steps - 1 else values[step + 1]
            next_value = np.where(
                terminated[step],
                0.0,
                np.where(truncated[step], terminal_values[step], next_values),
            )
            continuing = np.logical_not(ended[step]).astype(np.float64)
            delta = rewards[step] + discount * next_value - values[step]
            running = delta + discount * trace * continuing * running
            advantages[step] = running

        self._arrays["advantage"][...] = advantages
        self._arrays["return"][...] = advantages + values
        self._advantages_ready = True

    def minibatches(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> Iterator[RolloutMinibatch]:
        """Yield one shuffled epoch of contiguous minibatches.

        The permutation is drawn once from ``rng``, so the same generator state gives the
        same order. Every row appears exactly once, and the final batch may be smaller.

        Args:
            batch_size: Rows per minibatch.
            rng: Generator used for the permutation.

        Yields:
            Gathered copies of the rows in each batch.

        Raises:
            RuntimeError: If advantages have not been computed.
            ValueError: If ``batch_size`` is not positive.
        """
        if not self._advantages_ready:
            raise RuntimeError("compute_returns_and_advantages() must run before minibatching")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        total = self._layout.n_steps * self._layout.n_envs
        order = rng.permutation(total).astype(np.int64)
        for start in range(0, total, batch_size):
            indices = order[start : start + batch_size]
            yield RolloutMinibatch(
                indices=indices,
                observations={
                    name: self._flat(f"observation/{name}").take(indices, axis=0)
                    for name in self._layout.observations
                },
                actions=self._flat("action").take(indices, axis=0),
                log_probs=self._flat("log_prob").take(indices, axis=0),
                values=self._flat("value").take(indices, axis=0),
                advantages=self._flat("advantage").take(indices, axis=0),
                returns=self._flat("return").take(indices, axis=0),
                setup_masks=self._gather_optional("setup_mask", indices),
                setup_classes=self._gather_optional("setup_class", indices),
                recurrent_states=self._gather_optional("recurrent_state", indices),
            )

    def state_dict(self) -> dict[str, Any]:
        """Return a copy of the complete buffer state for checkpointing.

        Returns:
            A mapping with the schema version, the JSON-compatible layout, the write
            position, the advantage flag and copies of every stored array.
        """
        return {
            "schema": ROLLOUT_STORE_SCHEMA_VERSION,
            "layout": _layout_to_json(self._layout),
            "position": self._position,
            "advantages_ready": self._advantages_ready,
            "arrays": {key: array.copy() for key, array in self._arrays.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict` into this store.

        Every check runs before any array is written, so a rejected state leaves this
        store unchanged.

        Args:
            state: Mapping produced by :meth:`state_dict`.

        Raises:
            ValueError: If the schema, layout, position, array set or array shapes do not
                match this store, or the advantage flag contradicts the position.
        """
        if state.get("schema") != ROLLOUT_STORE_SCHEMA_VERSION:
            raise ValueError(f"unsupported rollout store schema {state.get('schema')!r}")
        if json.dumps(state.get("layout"), default=str) != json.dumps(
            _layout_to_json(self._layout)
        ):
            raise ValueError("rollout state layout does not match this store")
        position = state.get("position")
        if not isinstance(position, int) or not 0 <= position <= self._layout.n_steps:
            raise ValueError(f"rollout position {position!r} is outside the layout")
        advantages_ready = state.get("advantages_ready")
        if not isinstance(advantages_ready, bool):
            raise ValueError("advantages_ready must be a boolean")
        if advantages_ready and position != self._layout.n_steps:
            raise ValueError("advantages can only be ready for a full rollout")
        arrays = state.get("arrays")
        if not isinstance(arrays, Mapping) or set(arrays) != set(self._arrays):
            raise ValueError("rollout state arrays do not match the layout")
        for key, target in self._arrays.items():
            source = np.asarray(arrays[key])
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(
                    f"array {key!r} must be {target.dtype} {target.shape}, "
                    f"got {source.dtype} {source.shape}"
                )
        for key, target in self._arrays.items():
            target[...] = np.asarray(arrays[key])
        self._position = position
        self._advantages_ready = advantages_ready

    def save_npz(self, path: Path) -> None:
        """Write the buffer state to a NumPy archive that needs no pickle to read.

        Args:
            path: Destination file. It is created or overwritten.
        """
        state = self.state_dict()
        keys = list(state["arrays"])
        payload: dict[str, Any] = {
            f"{_ARRAY_KEY_PREFIX}{index:04d}": state["arrays"][key]
            for index, key in enumerate(keys)
        }
        metadata = {
            "schema": state["schema"],
            "layout": state["layout"],
            "position": state["position"],
            "advantages_ready": state["advantages_ready"],
            "array_keys": keys,
        }
        payload[_METADATA_KEY] = np.array(json.dumps(metadata))
        with path.open("wb") as handle:
            np.savez(handle, **payload)

    @classmethod
    def load_npz(cls, path: Path) -> TypedRolloutStore:
        """Read a buffer state written by :meth:`save_npz`.

        Args:
            path: Archive produced by :meth:`save_npz`.

        Returns:
            A store with the saved layout and contents.

        Raises:
            ValueError: If the archive does not hold a valid rollout state.
        """
        with np.load(path, allow_pickle=False) as archive:
            if _METADATA_KEY not in archive.files:
                raise ValueError(f"{path} has no rollout metadata")
            metadata = json.loads(str(archive[_METADATA_KEY]))
            keys = metadata["array_keys"]
            arrays = {
                key: np.array(archive[f"{_ARRAY_KEY_PREFIX}{index:04d}"])
                for index, key in enumerate(keys)
            }
        store = cls(_layout_from_json(metadata["layout"]))
        store.load_state_dict(
            {
                "schema": metadata["schema"],
                "layout": metadata["layout"],
                "position": metadata["position"],
                "advantages_ready": metadata["advantages_ready"],
                "arrays": arrays,
            }
        )
        return store

    def _flat(self, key: str) -> NDArray[Any]:
        """Return a ``[time * env, ...]`` view of one stored array.

        Args:
            key: Storage key of the array to flatten.

        Returns:
            A view that shares memory with the stored array.
        """
        array = self._arrays[key]
        return array.reshape(self._layout.n_steps * self._layout.n_envs, *array.shape[2:])

    def _gather_optional(self, key: str, indices: NDArray[np.int64]) -> NDArray[Any] | None:
        """Gather rows of a stored array when this layout allocates it, else ``None``.

        Args:
            key: Storage key of the optional array.
            indices: Flat row indices to gather.

        Returns:
            Gathered rows, or ``None`` when the layout does not allocate the array.
        """
        if key not in self._arrays:
            return None
        return self._flat(key).take(indices, axis=0)

    def _validated_rows(self, step: RolloutStep) -> dict[str, NDArray[Any]]:
        """Validate one step and return the coerced rows keyed by storage key.

        Args:
            step: Per-environment data for one collection step.

        Returns:
            Coerced copies of every field, keyed by storage key, ready to write.
        """
        layout = self._layout
        n_envs = layout.n_envs
        float_dtype = layout.float_dtype
        _require_keys("observations", step.observations, layout.observations)
        _require_keys("terminal_observations", step.terminal_observations, layout.observations)

        terminated = _coerce_row(
            "terminated", step.terminated, n_envs=n_envs, tail=(), dtype=np.dtype(np.bool_)
        )
        truncated = _coerce_row(
            "truncated", step.truncated, n_envs=n_envs, tail=(), dtype=np.dtype(np.bool_)
        )
        episode_starts = _coerce_row(
            "episode_starts", step.episode_starts, n_envs=n_envs, tail=(), dtype=np.dtype(np.bool_)
        )
        if bool(np.any(terminated & truncated)):
            raise ValueError("a transition cannot be both terminated and truncated")
        if self._position > 0:
            previous_ended = (
                self._arrays["terminated"][self._position - 1]
                | self._arrays["truncated"][self._position - 1]
            )
            if not np.array_equal(episode_starts, previous_ended):
                raise ValueError(
                    "episode_starts must equal the previous row's ended flags "
                    "(terminated or truncated)"
                )
        ended = terminated | truncated

        rows: dict[str, NDArray[Any]] = {}
        for name, field in layout.observations.items():
            rows[f"observation/{name}"] = _coerce_row(
                f"observations[{name!r}]",
                step.observations[name],
                n_envs=n_envs,
                tail=field.shape,
                dtype=field.dtype,
            )
            terminal = _coerce_row(
                f"terminal_observations[{name!r}]",
                step.terminal_observations[name],
                n_envs=n_envs,
                tail=field.shape,
                dtype=field.dtype,
            )
            rows[f"terminal_observation/{name}"] = np.where(
                _broadcast_flags(ended, terminal.ndim), terminal, np.zeros_like(terminal)
            )

        rows["action"] = _coerce_row(
            "actions", step.actions, n_envs=n_envs, tail=(layout.action_dim,), dtype=float_dtype
        )
        rows["reward"] = _coerce_row(
            "rewards", step.rewards, n_envs=n_envs, tail=(), dtype=float_dtype
        )
        rows["value"] = _coerce_row(
            "values", step.values, n_envs=n_envs, tail=(), dtype=float_dtype
        )
        rows["log_prob"] = _coerce_row(
            "log_probs", step.log_probs, n_envs=n_envs, tail=(), dtype=float_dtype
        )
        terminal_values = _coerce_row(
            "terminal_values", step.terminal_values, n_envs=n_envs, tail=(), dtype=float_dtype
        )
        rows["terminal_value"] = np.where(
            truncated, terminal_values, np.zeros_like(terminal_values)
        )
        policy_versions = _coerce_row(
            "policy_versions",
            step.policy_versions,
            n_envs=n_envs,
            tail=(),
            dtype=np.dtype(np.int64),
        )
        if bool(np.any(policy_versions < 0)):
            raise ValueError("policy_versions must be non-negative")
        rows["policy_version"] = policy_versions
        rows["terminated"] = terminated
        rows["truncated"] = truncated
        rows["episode_start"] = episode_starts

        if layout.recurrent_dim is None:
            if step.recurrent_states is not None:
                raise ValueError("recurrent_states given but the layout has no recurrent state")
        else:
            if step.recurrent_states is None:
                raise ValueError("the layout requires recurrent_states at every step")
            rows["recurrent_state"] = _coerce_row(
                "recurrent_states",
                step.recurrent_states,
                n_envs=n_envs,
                tail=(layout.recurrent_dim,),
                dtype=float_dtype,
            )

        if layout.setup_mask_size is None:
            if step.setup_masks is not None or step.setup_classes is not None:
                raise ValueError("setup masks given but the layout has no setup head")
        else:
            if step.setup_masks is None or step.setup_classes is None:
                raise ValueError("the layout requires setup_masks and setup_classes at every step")
            masks = _coerce_row(
                "setup_masks",
                step.setup_masks,
                n_envs=n_envs,
                tail=(layout.setup_mask_size,),
                dtype=np.dtype(np.bool_),
            )
            classes = _coerce_row(
                "setup_classes",
                step.setup_classes,
                n_envs=n_envs,
                tail=(),
                dtype=np.dtype(np.int64),
            )
            if not bool(np.all(masks.any(axis=1))):
                raise ValueError("every setup mask must allow at least one category")
            if bool(np.any((classes < 0) | (classes >= layout.setup_mask_size))):
                raise ValueError("setup_classes outside the setup mask")
            eligible = masks[np.arange(n_envs), classes]
            if not bool(np.all(eligible)):
                raise ValueError("executed setup category was not eligible under its mask")
            rows["setup_mask"] = masks
            rows["setup_class"] = classes
        return rows


def _field_specs(layout: RolloutLayout) -> tuple[tuple[str, tuple[int, ...], np.dtype[Any]], ...]:
    """Return ``(key, trailing_shape, dtype)`` for every stored array in a fixed order.

    Args:
        layout: Layout whose fields define the storage.

    Returns:
        Specifications in the canonical storage order.
    """
    float_dtype = layout.float_dtype
    bool_dtype = np.dtype(np.bool_)
    int_dtype = np.dtype(np.int64)
    specs: list[tuple[str, tuple[int, ...], np.dtype[Any]]] = []
    for name, field in layout.observations.items():
        specs.append((f"observation/{name}", field.shape, field.dtype))
    for name, field in layout.observations.items():
        specs.append((f"terminal_observation/{name}", field.shape, field.dtype))
    specs.extend(
        [
            ("action", (layout.action_dim,), float_dtype),
            ("reward", (), float_dtype),
            ("value", (), float_dtype),
            ("log_prob", (), float_dtype),
            ("terminal_value", (), float_dtype),
            ("advantage", (), float_dtype),
            ("return", (), float_dtype),
            ("terminated", (), bool_dtype),
            ("truncated", (), bool_dtype),
            ("episode_start", (), bool_dtype),
            ("policy_version", (), int_dtype),
        ]
    )
    if layout.recurrent_dim is not None:
        specs.append(("recurrent_state", (layout.recurrent_dim,), float_dtype))
    if layout.setup_mask_size is not None:
        specs.append(("setup_mask", (layout.setup_mask_size,), bool_dtype))
        specs.append(("setup_class", (), int_dtype))
    return tuple(specs)


def _coerce_row(
    label: str,
    value: ArrayLike,
    *,
    n_envs: int,
    tail: tuple[int, ...],
    dtype: np.dtype[Any],
) -> NDArray[Any]:
    """Check one per-environment array and return a copy in the storage dtype.

    Args:
        label: Field name used in error messages.
        value: Array-like input for one step.
        n_envs: Expected leading dimension.
        tail: Expected trailing shape of one environment row.
        dtype: Storage dtype the value must match in kind.

    Returns:
        A coerced copy with the declared dtype.

    Raises:
        ValueError: If the shape is wrong or a floating value is not finite.
        TypeError: If the dtype kind does not match.
    """
    array = np.asarray(value)
    expected = (n_envs, *tail)
    if array.shape != expected:
        raise ValueError(f"{label} must have shape {expected}, got {array.shape}")
    if dtype == np.bool_:
        if array.dtype != np.bool_:
            raise TypeError(f"{label} must be boolean, got {array.dtype}")
    elif np.issubdtype(dtype, np.floating):
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{label} must be floating point, got {array.dtype}")
    elif not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{label} must be integer, got {array.dtype}")
    coerced = array.astype(dtype)
    if np.issubdtype(dtype, np.floating) and not bool(np.all(np.isfinite(coerced))):
        raise ValueError(f"{label} must be finite")
    return coerced


def _require_keys(label: str, provided: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Raise unless the provided mapping has exactly the expected field names.

    Args:
        label: Mapping name used in error messages.
        provided: Field mapping supplied by the caller.
        expected: Field mapping declared by the layout.

    Raises:
        ValueError: If any field is missing or unexpected.
    """
    if set(provided) != set(expected):
        missing = sorted(set(expected) - set(provided))
        extra = sorted(set(provided) - set(expected))
        raise ValueError(f"{label} fields differ from the layout: missing {missing}, extra {extra}")


def _broadcast_flags(flags: NDArray[np.bool_], ndim: int) -> NDArray[np.bool_]:
    """Reshape a per-env flag vector so it broadcasts over a value with ``ndim`` dimensions.

    Args:
        flags: Boolean flags with shape ``(n_envs,)``.
        ndim: Number of dimensions of the value the flags apply to.

    Returns:
        Flags with shape ``(n_envs, 1, ...)`` that broadcast over the value.
    """
    return flags.reshape(flags.shape + (1,) * (ndim - 1))


def _unit_interval(label: str, value: float) -> float:
    """Return ``value`` as a float after checking that it is finite and in ``[0, 1]``.

    Args:
        label: Parameter name used in error messages.
        value: Candidate factor.

    Returns:
        The factor as a Python float.

    Raises:
        ValueError: If the value is not finite or lies outside ``[0, 1]``.
    """
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1], got {value}")
    return number


def _layout_to_json(layout: RolloutLayout) -> dict[str, Any]:
    """Return the JSON-compatible form of a layout; observation order is preserved.

    Args:
        layout: Layout to serialize.

    Returns:
        A JSON-serializable mapping of the layout fields.
    """
    return {
        "n_steps": layout.n_steps,
        "n_envs": layout.n_envs,
        "action_dim": layout.action_dim,
        "float_dtype": layout.float_dtype.name,
        "recurrent_dim": layout.recurrent_dim,
        "setup_mask_size": layout.setup_mask_size,
        "observations": {
            name: {"shape": list(field.shape), "dtype": field.dtype.name}
            for name, field in layout.observations.items()
        },
    }


def _layout_from_json(payload: Mapping[str, Any]) -> RolloutLayout:
    """Rebuild a layout from its JSON-compatible form.

    Args:
        payload: Mapping produced by ``_layout_to_json``.

    Returns:
        The reconstructed layout.
    """
    observations = {
        name: ArrayField(
            shape=tuple(int(dim) for dim in spec["shape"]),
            dtype=np.dtype(spec["dtype"]),
        )
        for name, spec in payload["observations"].items()
    }
    recurrent_dim = payload["recurrent_dim"]
    setup_mask_size = payload["setup_mask_size"]
    return RolloutLayout(
        n_steps=int(payload["n_steps"]),
        n_envs=int(payload["n_envs"]),
        action_dim=int(payload["action_dim"]),
        observations=observations,
        float_dtype=np.dtype(payload["float_dtype"]),
        recurrent_dim=None if recurrent_dim is None else int(recurrent_dim),
        setup_mask_size=None if setup_mask_size is None else int(setup_mask_size),
    )


__all__ = [
    "ROLLOUT_STORE_SCHEMA_VERSION",
    "ArrayField",
    "RolloutLayout",
    "RolloutMinibatch",
    "RolloutStep",
    "TypedRolloutStore",
]
