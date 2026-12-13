"""Typed ring storage for off-policy (SAC) replay transitions with explicit capacity.

Transitions are stored as ``[slot, env, ...]`` arrays allocated once from a
validated :class:`ReplayLayout`. Each :meth:`TypedReplayStore.add` call writes
one row, one transition per environment, at the ring position and advances it.
When the ring is full the oldest row is overwritten. That eviction is the ring
semantics, not a silent drop: :attr:`TypedReplayStore.evicted_rows` reports how
many rows have been overwritten, and the capacity is fixed in the layout.

Sampling draws only from filled slots. Index draws follow the legacy NumPy
``RandomState`` call order used by Stable-Baselines3 ``ReplayBuffer.sample``
(batch slots first, then environments), so with the same seed and the same
stored rows the sampled transitions match that buffer exactly. Terminated and
truncated flags are stored separately. Sampling reports ``terminated`` only,
which is the bootstrap flag that Stable-Baselines3 derives with timeout handling.

This is an offline storage core. The SB3 SAC path still uses its own replay
buffer, and no learning behaviour changes because this module exists.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from learning.rl.rollout_store import ArrayField

REPLAY_STORE_SCHEMA_VERSION: Final = "replay-store-v1"
_SUPPORTED_FLOAT_DTYPES: Final = (np.dtype(np.float32), np.dtype(np.float64))


@dataclass(frozen=True, slots=True)
class ReplayLayout:
    """Shape contract of one replay ring; fixes every allocation and every row check.

    Attributes:
        capacity: Number of time rows the ring holds before it overwrites the oldest.
        n_envs: Environments written at every row (the env axis).
        action_dim: Length of one executed action vector.
        observations: Named observation fields in declared order.
        float_dtype: Storage dtype for actions and rewards. Must be float32 or float64.
    """

    capacity: int
    n_envs: int
    action_dim: int
    observations: Mapping[str, ArrayField]
    float_dtype: np.dtype[Any] = np.dtype(np.float32)

    def __post_init__(self) -> None:
        """Validate every dimension and field before any storage is allocated.

        Raises:
            ValueError: If a dimension is not positive, no observation field is declared,
                a name is empty, or the float dtype is unsupported.
        """
        for label, value in (
            ("capacity", self.capacity),
            ("n_envs", self.n_envs),
            ("action_dim", self.action_dim),
        ):
            if value < 1:
                raise ValueError(f"{label} must be positive, got {value}")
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
class ReplayStep:
    """One replay row: one transition per environment, in environment-index order.

    Attributes:
        observations: Observation fields before the action, each ``[n_envs, *shape]``.
        next_observations: Observation fields after the action, each ``[n_envs, *shape]``.
            For a truncated episode this is the real final observation, not a reset one.
        actions: Executed actions, ``[n_envs, action_dim]``.
        rewards: Rewards, ``[n_envs]``.
        terminated: True where the episode ended by its own dynamics, ``[n_envs]``.
        truncated: True where the episode ended by a time limit, ``[n_envs]``.
    """

    observations: Mapping[str, ArrayLike]
    next_observations: Mapping[str, ArrayLike]
    actions: ArrayLike
    rewards: ArrayLike
    terminated: ArrayLike
    truncated: ArrayLike


@dataclass(frozen=True, slots=True)
class ReplaySample:
    """A gathered minibatch of replay transitions.

    Attributes:
        slot_indices: Ring slot of each sampled transition, ``[batch]``.
        env_indices: Environment of each sampled transition, ``[batch]``.
        observations: Observation fields before the action, each ``[batch, *shape]``.
        actions: Actions, ``[batch, action_dim]``.
        next_observations: Observation fields after the action, each ``[batch, *shape]``.
        rewards: Rewards, ``[batch]``.
        terminated: Bootstrap flag. A truncated transition is not terminal, ``[batch]``.
    """

    slot_indices: NDArray[np.int64]
    env_indices: NDArray[np.int64]
    observations: dict[str, NDArray[Any]]
    actions: NDArray[Any]
    next_observations: dict[str, NDArray[Any]]
    rewards: NDArray[Any]
    terminated: NDArray[np.bool_]


class TypedReplayStore:
    """Fixed-capacity ring of replay transitions with validated, atomic writes.

    A write validates every field before it mutates anything. A rejected row leaves
    the ring unchanged. Writes never block, and the oldest row is evicted once the
    ring is full. Callers can see that through :attr:`evicted_rows`.
    """

    def __init__(self, layout: ReplayLayout) -> None:
        """Allocate every array once from the layout.

        Args:
            layout: Shape and dtype contract of the ring.
        """
        self._layout = layout
        capacity, n_envs = layout.capacity, layout.n_envs
        self._arrays: dict[str, NDArray[Any]] = {
            f"obs/{name}": np.zeros((capacity, n_envs, *field.shape), dtype=field.dtype)
            for name, field in layout.observations.items()
        }
        self._arrays.update(
            {
                f"next_obs/{name}": np.zeros((capacity, n_envs, *field.shape), dtype=field.dtype)
                for name, field in layout.observations.items()
            }
        )
        self._arrays["action"] = np.zeros((capacity, n_envs, layout.action_dim), layout.float_dtype)
        self._arrays["reward"] = np.zeros((capacity, n_envs), layout.float_dtype)
        self._arrays["terminated"] = np.zeros((capacity, n_envs), dtype=np.bool_)
        self._arrays["truncated"] = np.zeros((capacity, n_envs), dtype=np.bool_)
        self._position = 0
        self._rows_written = 0

    @property
    def layout(self) -> ReplayLayout:
        """Return the layout this ring was allocated from.

        Returns:
            The layout fixed at construction time.
        """
        return self._layout

    @property
    def capacity(self) -> int:
        """Return the number of time rows the ring can hold.

        Returns:
            The layout capacity.
        """
        return self._layout.capacity

    @property
    def size(self) -> int:
        """Return the number of filled rows, which is the sampling range.

        Returns:
            Filled rows, from zero to ``capacity``.
        """
        return min(self._rows_written, self._layout.capacity)

    @property
    def position(self) -> int:
        """Return the ring slot that the next row will overwrite or fill.

        Returns:
            Slot index in ``[0, capacity)``.
        """
        return self._position

    @property
    def rows_written(self) -> int:
        """Return the total number of rows ever added.

        Returns:
            Count of successful writes since construction or the last state load.
        """
        return self._rows_written

    @property
    def evicted_rows(self) -> int:
        """Return how many rows the ring has overwritten.

        Returns:
            ``max(0, rows_written - capacity)``.
        """
        return max(0, self._rows_written - self._layout.capacity)

    def array(self, key: str) -> NDArray[Any]:
        """Return a read-only view of one stored array.

        Args:
            key: Storage key such as ``"reward"``, ``"action"``, ``"terminated"``,
                ``"obs/<name>"`` or ``"next_obs/<name>"``.

        Returns:
            A non-writeable view with shape ``(capacity, n_envs, *field_shape)``.

        Raises:
            KeyError: If the key is not a stored array of this layout.
        """
        if key not in self._arrays:
            raise KeyError(f"no stored array named {key!r}")
        view = self._arrays[key].view()
        view.flags.writeable = False
        return view

    def add(self, step: ReplayStep) -> None:
        """Write one row of transitions at the ring position and advance it.

        Args:
            step: Per-environment transitions in environment-index order.

        Raises:
            ValueError: If a field has the wrong shape, a float value is not finite, or
                a row marks both terminated and truncated for one environment.
            TypeError: If a field has the wrong dtype kind.
        """
        rows = self._validated_rows(step)
        for key, value in rows.items():
            self._arrays[key][self._position] = value
        self._position = (self._position + 1) % self._layout.capacity
        self._rows_written += 1

    def sample(self, batch_size: int, rng: np.random.RandomState) -> ReplaySample:
        """Draw a minibatch uniformly from filled slots and environments.

        The draw order matches Stable-Baselines3 ``ReplayBuffer.sample``: slots are
        drawn from ``[0, size)``, then environments from ``[0, n_envs)``. Equal seeds and
        equal stored rows therefore give equal samples.

        Args:
            batch_size: Transitions to draw; repeats are allowed.
            rng: Legacy NumPy generator. Its stream is consumed by the draw.

        Returns:
            Gathered copies of the sampled transitions.

        Raises:
            RuntimeError: If the ring holds no rows yet.
            ValueError: If ``batch_size`` is not positive.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty replay store")
        slots = np.asarray(rng.randint(0, self.size, size=batch_size), dtype=np.int64)
        envs = np.asarray(rng.randint(0, self._layout.n_envs, size=batch_size), dtype=np.int64)
        return ReplaySample(
            slot_indices=slots,
            env_indices=envs,
            observations={
                name: self._arrays[f"obs/{name}"][slots, envs] for name in self._layout.observations
            },
            actions=self._arrays["action"][slots, envs],
            next_observations={
                name: self._arrays[f"next_obs/{name}"][slots, envs]
                for name in self._layout.observations
            },
            rewards=self._arrays["reward"][slots, envs],
            terminated=self._arrays["terminated"][slots, envs].copy(),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a copy of the complete ring state for checkpointing.

        Returns:
            A mapping with the schema version, the JSON-compatible layout, the ring
            position, the written-row count and copies of every stored array.
        """
        return {
            "schema": REPLAY_STORE_SCHEMA_VERSION,
            "layout": _layout_to_json(self._layout),
            "position": self._position,
            "rows_written": self._rows_written,
            "arrays": {key: array.copy() for key, array in self._arrays.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict` into this ring.

        Every check runs before any array is written, so a rejected state leaves this
        ring unchanged.

        Args:
            state: Mapping produced by :meth:`state_dict`.

        Raises:
            ValueError: If the schema, layout, position, counts, array set or array
                shapes do not match this ring.
        """
        if state.get("schema") != REPLAY_STORE_SCHEMA_VERSION:
            raise ValueError(f"unsupported replay store schema {state.get('schema')!r}")
        if json.dumps(state.get("layout"), default=str) != json.dumps(
            _layout_to_json(self._layout)
        ):
            raise ValueError("replay state layout does not match this store")
        position = state.get("position")
        if not isinstance(position, int) or not 0 <= position < self._layout.capacity:
            raise ValueError(f"replay position {position!r} is outside the layout")
        rows_written = state.get("rows_written")
        if not isinstance(rows_written, int) or rows_written < 0:
            raise ValueError(f"rows_written must be a non-negative integer, got {rows_written!r}")
        if rows_written < self._layout.capacity and position != rows_written:
            raise ValueError("an unfilled ring must have position equal to rows_written")
        arrays = state.get("arrays")
        if not isinstance(arrays, Mapping) or set(arrays) != set(self._arrays):
            raise ValueError("replay state arrays do not match the layout")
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
        self._rows_written = rows_written

    def _validated_rows(self, step: ReplayStep) -> dict[str, NDArray[Any]]:
        """Check and coerce one row; no storage is touched here.

        Args:
            step: Row to validate.

        Returns:
            Arrays keyed by storage key, each shaped for one ring slot.

        Raises:
            ValueError: If a shape or finiteness check fails, or flags are contradictory.
            TypeError: If a dtype kind is wrong.
        """
        n_envs = self._layout.n_envs
        rows: dict[str, NDArray[Any]] = {}
        for label, source in (
            ("observation", step.observations),
            ("next observation", step.next_observations),
        ):
            _require_keys(label, source, self._layout.observations)
        for name, field in self._layout.observations.items():
            expected = (n_envs, *field.shape)
            rows[f"obs/{name}"] = _checked(
                f"observation/{name}", step.observations[name], expected, field.dtype
            )
            rows[f"next_obs/{name}"] = _checked(
                f"next observation/{name}", step.next_observations[name], expected, field.dtype
            )
        rows["action"] = _checked(
            "action", step.actions, (n_envs, self._layout.action_dim), self._layout.float_dtype
        )
        rows["reward"] = _checked("reward", step.rewards, (n_envs,), self._layout.float_dtype)
        terminated = _checked("terminated", step.terminated, (n_envs,), np.dtype(np.bool_))
        truncated = _checked("truncated", step.truncated, (n_envs,), np.dtype(np.bool_))
        if np.any(terminated & truncated):
            raise ValueError("an environment cannot be both terminated and truncated")
        rows["terminated"] = terminated
        rows["truncated"] = truncated
        return rows


def _checked(
    label: str, value: ArrayLike, shape: tuple[int, ...], dtype: np.dtype[Any]
) -> NDArray[Any]:
    """Check the shape and dtype kind of one value and return it in the storage dtype.

    Args:
        label: Field name used in error messages.
        value: Value supplied by the caller.
        shape: Required shape.
        dtype: Storage dtype of the target array.

    Returns:
        The value converted to ``dtype``.

    Raises:
        ValueError: If the shape is wrong or a float value is not finite.
        TypeError: If the dtype kind cannot be stored in the target dtype.
    """
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {array.shape}")
    if dtype.kind == "b":
        if array.dtype.kind != "b":
            raise TypeError(f"{label} must be boolean, got {array.dtype}")
    elif dtype.kind in "iu":
        if array.dtype.kind not in "iu":
            raise TypeError(f"{label} must be integer, got {array.dtype}")
    elif array.dtype.kind not in "iuf":
        raise TypeError(f"{label} must be numeric, got {array.dtype}")
    elif not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{label} must be finite")
    return array.astype(dtype, copy=False)


def _require_keys(label: str, provided: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Require exactly the declared observation names in one mapping.

    Args:
        label: Mapping name used in error messages.
        provided: Caller's mapping.
        expected: Declared observation fields.

    Raises:
        ValueError: If a field is missing or undeclared.
    """
    missing = sorted(set(expected) - set(provided))
    extra = sorted(set(provided) - set(expected))
    if missing or extra:
        raise ValueError(f"{label} fields must match the layout; missing {missing}, extra {extra}")


def _layout_to_json(layout: ReplayLayout) -> dict[str, Any]:
    """Serialise a layout into JSON-compatible values.

    Args:
        layout: Layout to serialise.

    Returns:
        A mapping that round-trips through ``json``.
    """
    return {
        "capacity": layout.capacity,
        "n_envs": layout.n_envs,
        "action_dim": layout.action_dim,
        "float_dtype": layout.float_dtype.str,
        "observations": {
            name: {"shape": list(field.shape), "dtype": field.dtype.str}
            for name, field in layout.observations.items()
        },
    }


__all__ = [
    "REPLAY_STORE_SCHEMA_VERSION",
    "ReplayLayout",
    "ReplaySample",
    "ReplayStep",
    "TypedReplayStore",
]
