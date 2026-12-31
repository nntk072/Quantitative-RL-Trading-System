"""Non-strippable runtime invariant checks for production quantitative code.

Unlike Python's built-in ``assert`` statement (which is completely removed under
``python -O`` / ``PYTHONOPTIMIZE=1``), every helper in this module always runs
and raises :class:`InvariantViolationError` with structured diagnostic context.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

_T = TypeVar("_T")


class InvariantViolationError(RuntimeError):
    """Raised when a mandatory runtime contract or safety invariant fails."""


def require_present(value: _T | None, message: str) -> _T:
    """Return a required value or raise the standard invariant error.

    Args:
        value: Value required by the caller.
        message: Error message when the value is absent.

    Returns:
        The value, after checking that it is present.
    """
    if value is None:
        raise InvariantViolationError(message)
    return value


def require(
    condition: bool,
    message: str,
    *,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Enforce a runtime invariant unconditionally, even under ``python -O``.

    Args:
        condition: Boolean predicate that must hold.
        message: Clear human-readable description of the violated invariant.
        context: Optional non-secret diagnostic key-value pairs appended to the error.

    Raises:
        InvariantViolationError: If ``condition`` evaluates to ``False``.
    """
    if condition:
        return
    if context:
        details = ", ".join(f"{key}={value!r}" for key, value in sorted(context.items()))
        raise InvariantViolationError(f"{message} ({details})")
    raise InvariantViolationError(message)


def require_finite(value: float, name: str) -> float:
    """Verify that ``value`` is a real, finite floating-point number.

    Args:
        value: Numeric value to check.
        name: Field or variable name included in any error message.

    Returns:
        The validated ``float`` value.

    Raises:
        InvariantViolationError: If ``value`` is ``NaN`` or infinite.
    """
    coerced = float(value)
    require(math.isfinite(coerced), f"{name} must be finite", context={name: value})
    return coerced


def require_positive(value: float, name: str) -> float:
    """Verify that ``value`` is finite and strictly greater than zero.

    Args:
        value: Numeric value to check.
        name: Field or variable name included in any error message.

    Returns:
        The validated positive ``float`` value.

    Raises:
        InvariantViolationError: If ``value`` is non-finite or ``<= 0``.
    """
    coerced = require_finite(value, name)
    require(coerced > 0.0, f"{name} must be strictly positive", context={name: coerced})
    return coerced


def require_monotonic_non_decreasing(values: Sequence[float | int], name: str) -> None:
    """Verify that a sequence never decreases (chronological / ordered invariant).

    Args:
        values: Ordered numeric or timestamp sequence.
        name: Sequence label included in any error message.

    Raises:
        InvariantViolationError: If any adjacent pair satisfies ``values[i] < values[i - 1]``.
    """
    for idx in range(1, len(values)):
        prev_val = values[idx - 1]
        curr_val = values[idx]
        require(
            curr_val >= prev_val,
            f"{name} must be monotonically non-decreasing",
            context={"index": idx, "previous": prev_val, "current": curr_val},
        )
