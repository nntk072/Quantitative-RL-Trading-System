"""Seed and deterministic run helpers."""

from __future__ import annotations

from typing import Any

from learning.rl.checkpoint import seed_global_rngs


def _setup_rngs(seed: int) -> None:
    """Seed numpy, random, and torch for reproducible training.

    Args:
        seed: Random seed used to make sampling reproducible.
    """
    seed_global_rngs(seed)


def _direction_summary(trades: Any) -> dict[str, int]:
    """Count the long and short trades and the open events in an evaluate_model trade log.

    Args:
        trades: Trade records from ``evaluate_model``.

    Returns:
        Counts of ``long``, ``short``, and ``opens``; all zero when the log has no records.
    """
    if trades is None or getattr(trades, "empty", True):
        return {"long": 0, "short": 0, "opens": 0}
    opens = trades[trades["type"] == "open"] if "type" in trades.columns else trades
    if opens.empty or "direction" not in opens.columns:
        return {"long": 0, "short": 0, "opens": 0}
    dirs = opens["direction"].astype(int)
    return {
        "long": int((dirs == 1).sum()),
        "short": int((dirs == -1).sum()),
        "opens": int(len(opens)),
    }
