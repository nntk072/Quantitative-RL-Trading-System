"""Decision tape: the exact action sequence of one episode, recorded and replayed.

A recording wrapper stores every action a policy returns, in call order. The
tape can be hashed, stored, and replayed later. Replaying a tape through the same
environment must reproduce the same episode, so a rerun of a recorded decision
path is checkable. A policy that is not deterministic is still recorded. The tape
then pins the decisions that were actually taken.

Actions keep their kind: a Python or NumPy integer stays an integer, a scalar
float stays a float, and a vector comes back as ``float32`` as the environment
expects. Every value must be finite. Integer values must be integral.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

TAPE_SCHEMA_VERSION: Final = "qrl.decision_tape.v1"
TapeKind = Literal["int", "float", "vector"]
_KINDS: Final = frozenset({"int", "float", "vector"})
_EXACT_INTEGER_LIMIT: Final = 2**53


@dataclass(frozen=True)
class DecisionTape:
    """Immutable, hashable record of the actions of one episode.

    Attributes:
        kind: Action kind shared by every row.
        rows: One tuple of float values per decision. Scalars have one value.
    """

    kind: TapeKind
    rows: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        """Validate the kind, the row widths, and every value.

        Raises:
            ValueError: If the kind is unknown, widths disagree, or a value is not finite
                or, for integer actions, not an exact integer.
        """
        if self.kind not in _KINDS:
            raise ValueError(f"unknown decision tape kind: {self.kind!r}")
        widths = {len(row) for row in self.rows}
        if self.kind != "vector" and widths not in ({1}, set()):
            raise ValueError("scalar decision tapes must have exactly one value per row")
        if len(widths) > 1:
            raise ValueError("vector decision tape rows must share one width")
        for row in self.rows:
            for value in row:
                _check_value(self.kind, value)

    def __len__(self) -> int:
        """Return the number of recorded decisions.

        Returns:
            Number of rows.
        """
        return len(self.rows)

    def digest(self) -> str:
        """Return the SHA-256 of the tape's canonical JSON form.

        Returns:
            Lowercase hexadecimal digest.
        """
        payload = {
            "schema_version": TAPE_SCHEMA_VERSION,
            "kind": self.kind,
            "rows": [list(row) for row in self.rows],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class RecordingActionFn:
    """Wrap an action function and record every action it returns.

    The wrapped function's return value is passed through unchanged, so the
    recorder does not alter the episode.
    """

    def __init__(self, action_fn: Callable[[Any], Any]) -> None:
        """Bind the recorder to the action function it observes.

        Args:
            action_fn: Policy or baseline mapping an observation to an action.
        """
        self._action_fn = action_fn
        self._kind: TapeKind | None = None
        self._rows: list[tuple[float, ...]] = []

    def __call__(self, observation: Any) -> Any:
        """Return the wrapped action and record it.

        Args:
            observation: Observation passed to the wrapped function.

        Returns:
            The action returned by the wrapped function.

        Raises:
            ValueError: If an action is non-finite, has an unsupported type, or changes kind.
        """
        action = self._action_fn(observation)
        kind, row = _encode(action)
        if self._kind is None:
            self._kind = kind
        elif self._kind != kind:
            raise ValueError(f"decision kind changed from {self._kind} to {kind}")
        if self._rows and kind == "vector" and len(row) != len(self._rows[0]):
            raise ValueError("vector decisions must keep one width across the episode")
        self._rows.append(row)
        return action

    def tape(self) -> DecisionTape:
        """Return the tape of the decisions recorded so far.

        Returns:
            The decision tape. An episode with no decisions yields an empty float tape.
        """
        return DecisionTape(kind=self._kind or "float", rows=tuple(self._rows))


class ReplayActionFn:
    """Return the recorded actions of a tape in order, for deterministic replay."""

    def __init__(self, tape: DecisionTape) -> None:
        """Bind the replay to a tape.

        Args:
            tape: Tape to replay from its first decision.
        """
        self._tape = tape
        self._position = 0

    def __call__(self, observation: Any) -> Any:
        """Return the next recorded action; the observation is not consulted.

        Args:
            observation: Ignored. The tape fixes the decisions.

        Returns:
            The next action, typed as its recorded kind.

        Raises:
            ValueError: If the tape has no decision left.
        """
        del observation
        if self._position >= len(self._tape):
            raise ValueError("decision tape is exhausted")
        row = self._tape.rows[self._position]
        self._position += 1
        return _decode(self._tape.kind, row)

    @property
    def remaining(self) -> int:
        """Return the number of recorded decisions not yet replayed.

        Returns:
            Count of unused decisions.
        """
        return len(self._tape) - self._position


def _check_value(kind: TapeKind, value: float) -> None:
    """Validate one recorded value for its kind.

    Args:
        kind: Action kind.
        value: Recorded value.

    Raises:
        ValueError: If the value is not finite, or an integer action is not an exact integer.
    """
    if not math.isfinite(value):
        raise ValueError("decision tape values must be finite")
    if kind == "int" and (not value.is_integer() or abs(value) > _EXACT_INTEGER_LIMIT):
        raise ValueError("integer decisions must be exact integers")


def _encode(action: Any) -> tuple[TapeKind, tuple[float, ...]]:
    """Convert one action to its kind and float row.

    Args:
        action: Action returned by a policy.

    Returns:
        Kind and row of float values.

    Raises:
        ValueError: If the action is boolean, non-finite, or not an integer or float.
    """
    if isinstance(action, (bool, np.bool_)):
        raise ValueError("boolean actions are not supported by the decision tape")
    if isinstance(action, (int, np.integer)):
        value = float(action)
        _check_value("int", value)
        return "int", (value,)
    if np.ndim(action) == 0 and isinstance(action, (float, np.floating)):
        value = float(action)
        _check_value("float", value)
        return "float", (value,)
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    row = tuple(float(v) for v in values)
    for value in row:
        _check_value("vector", value)
    return "vector", row


def _decode(kind: TapeKind, row: tuple[float, ...]) -> Any:
    """Convert one recorded row back to the action type of its kind.

    Args:
        kind: Recorded action kind.
        row: Recorded values.

    Returns:
        Python ``int``, Python ``float``, or a ``float32`` vector.
    """
    if kind == "int":
        return int(row[0])
    if kind == "float":
        return float(row[0])
    return np.asarray(row, dtype=np.float32)
