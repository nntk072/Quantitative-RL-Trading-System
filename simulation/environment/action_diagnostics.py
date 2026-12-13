"""Action-coordinate conversion used for environment telemetry."""

from __future__ import annotations

from typing import Any

import numpy as np

from decisioning.actions import ActionSchema
from decisioning.trade_setup import TradeSetupActionSchema

_DECISION_KEYS: tuple[str, ...] = (
    "action_direction",
    "action_intensity",
    "action_stop",
    "action_risk",
    "action_target",
    "action_sl_mode",
    "action_exit",
    "intensity_u",
    "stop_u",
    "risk_u",
    "target_u",
    "sl_mode_u",
    "exit_u",
)


def _empty_decision() -> dict[str, float]:
    """Return a decision-diagnostics mapping with every key set to NaN.

    Returns:
        Dict from each decision diagnostic key to ``float("nan")``.
    """
    return {key: float("nan") for key in _DECISION_KEYS}


def _at(values: np.ndarray[Any, Any], index: int) -> float:
    """Return ``values[index]`` as a float, or NaN when the array is too short.

    Args:
        values: Action coordinate array.
        index: Coordinate position.

    Returns:
        The coordinate as a float, or ``nan`` when ``index`` is out of range.
    """
    if values.size <= index:
        return float("nan")
    return float(values[index])


def _decision_from_action(
    raw: np.ndarray[Any, Any],
    unit: np.ndarray[Any, Any],
    schema: ActionSchema | TradeSetupActionSchema,
) -> dict[str, float]:
    """Record raw and unit-interval action coordinates under the schema's layout.

    Args:
        raw: Raw policy action coordinates.
        unit: Coordinates after the affine map to the unit interval.
        schema: Action schema whose ``indices`` name each coordinate.

    Returns:
        Decision mapping with ``action_<name>`` (raw) and ``<name>_u`` (unit) entries for every
        schema coordinate; other keys are NaN.
    """
    result = _empty_decision()
    for name, idx in schema.indices.items():
        result[f"action_{name}"] = _at(raw, idx)
        result[f"{name}_u"] = _at(unit, idx)
    return result


__all__ = ["_DECISION_KEYS", "_at", "_decision_from_action", "_empty_decision"]
