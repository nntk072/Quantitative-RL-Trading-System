"""Shared action-coordinate summary helpers for RL callbacks."""

from __future__ import annotations

from typing import Any

import numpy as np


def _action_coordinate_names(env: Any, width: int) -> list[str]:
    """Return one name per action coordinate, falling back to generic names.

    The names come from the environment's ``action_schema`` (a dict, or an object with
    ``to_dict``) under the ``coordinates`` key. Generic ``coordinate_<i>`` names are used when
    they are missing or their count differs from ``width``.

    Args:
        env: Environment whose ``action_schema`` supplies the coordinate names.
        width: Expected number of action coordinates.

    Returns:
        List of ``width`` coordinate names.
    """
    schema = getattr(env, "action_schema", None)
    to_dict = getattr(schema, "to_dict", None)
    if callable(to_dict):
        schema = to_dict()
    raw_names = schema.get("coordinates", ()) if isinstance(schema, dict) else ()
    names = [str(name) for name in raw_names] if isinstance(raw_names, (list, tuple)) else []
    return names if len(names) == width else [f"coordinate_{index}" for index in range(width)]


def _record_action_coordinates(
    totals: dict[str, dict[str, float]], action: Any, names: list[str]
) -> None:
    """Add one action's per-coordinate values to the running totals.

    ``totals`` is updated in place. Non-finite values are counted separately and excluded from
    the count, sum, sum of squares, and extremes. An action whose size differs from ``names``
    is skipped without changing ``totals``.

    Args:
        totals: Running per-coordinate statistics keyed by coordinate name. Entries are created
            on first use.
        action: Action vector. It is flattened before the values are read.
        names: Coordinate names, one per action element.
    """
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    if values.size != len(names):
        return
    for name, value in zip(names, values, strict=True):
        item = totals.setdefault(
            name,
            {
                "count": 0.0,
                "nonfinite_count": 0.0,
                "sum": 0.0,
                "sum_squares": 0.0,
                "min": float("inf"),
                "max": float("-inf"),
            },
        )
        if not np.isfinite(value):
            item["nonfinite_count"] += 1.0
            continue
        item["count"] += 1.0
        item["sum"] += float(value)
        item["sum_squares"] += float(value * value)
        item["min"] = min(item["min"], float(value))
        item["max"] = max(item["max"], float(value))


def _summarize_action_coordinates(
    totals: dict[str, dict[str, float]],
) -> dict[str, dict[str, float | int]]:
    """Turn running totals into per-coordinate count, mean, population std, and extremes.

    Entries with no finite values report NaN for ``mean``, ``std``, ``min``, and ``max``.

    Args:
        totals: Running per-coordinate statistics, as built by ``_record_action_coordinates``.

    Returns:
        Mapping from coordinate name to a dict with ``n`` (finite count), ``nonfinite_n``,
        ``mean``, ``std``, ``min``, and ``max``.
    """
    summary: dict[str, dict[str, float | int]] = {}
    for name, item in totals.items():
        count = int(item["count"])
        mean = item["sum"] / count if count else float("nan")
        variance = max(item["sum_squares"] / count - mean * mean, 0.0) if count else float("nan")
        summary[name] = {
            "n": count,
            "nonfinite_n": int(item["nonfinite_count"]),
            "mean": mean,
            "std": float(np.sqrt(variance)),
            "min": item["min"] if count else float("nan"),
            "max": item["max"] if count else float("nan"),
        }
    return summary
