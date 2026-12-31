"""In-sample activity and rollout-signal admissibility for completed training runs."""

from __future__ import annotations

from typing import Any

import pandas as pd


def assess_train_activity(
    n_trades: int,
    *,
    minimum_trades: int = 1,
    sparse_warning_below: int = 5,
) -> dict[str, object]:
    """Classify the number of completed training-replay trades, independently of survival.

    Args:
        n_trades: Completed trade count of the train replay.
        minimum_trades: Smallest trade count treated as active.
        sparse_warning_below: Trade count below which a sparse-activity warning is raised.

    Returns:
        Mapping with ``ok``, the counts, ``status``, and the ``warning`` flag.

    Raises:
        ValueError: When ``n_trades`` is negative or not an integer, ``minimum_trades`` is below one, or
            ``sparse_warning_below`` is below ``minimum_trades``.
    """
    if isinstance(n_trades, bool) or not isinstance(n_trades, int) or n_trades < 0:
        raise ValueError("n_trades must be a non-negative integer")
    if minimum_trades < 1:
        raise ValueError("minimum_trades must be at least one")
    if sparse_warning_below < minimum_trades:
        raise ValueError("sparse_warning_below must be at least minimum_trades")

    active = n_trades >= minimum_trades
    sparse = active and n_trades < sparse_warning_below
    status = "INACTIVE" if not active else "ACTIVE_SPARSE" if sparse else "ACTIVE"
    return {
        "ok": active,
        "n_trades": n_trades,
        "minimum_trades": minimum_trades,
        "status": status,
        "warning": sparse,
        "reason": "zero_train_replay_trades" if not active else "",
    }


def dead_rollout_limit(value: object) -> float | None:
    """Validate the configured ``training.max_dead_rollout_fraction``.

    Args:
        value: Raw configuration value; ``None`` means report only.

    Returns:
        The limit as a float, or ``None`` when no limit is configured.

    Raises:
        ValueError: If the value is not a number in ``[0, 1]``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("training.max_dead_rollout_fraction must be null or a number in [0, 1]")
    return float(value)


def assess_dead_rollouts(
    diagnostics: pd.DataFrame | None, *, max_fraction: float | None
) -> dict[str, Any]:
    """Measure rollouts that carried no reward signal and apply the optional limit.

    A rollout is dead when its ``rollout/reward_std`` is exactly zero.

    Args:
        diagnostics: Per-rollout learning diagnostics, or ``None`` when none were written.
        max_fraction: Largest admissible dead share; ``None`` reports without gating.

    Returns:
        Gate record. A configured limit fails closed when diagnostics are unavailable.
    """
    limit = dead_rollout_limit(max_fraction)
    gate: dict[str, Any] = {
        "ok": True,
        "n_rollouts": 0,
        "dead_rollout_fraction": None,
        "first_dead_timestep": None,
        "max_dead_rollout_fraction": limit,
        "reason": "",
    }
    if (
        diagnostics is None
        or diagnostics.empty
        or not {"timestep", "rollout/reward_std"} <= set(diagnostics.columns)
    ):
        if limit is not None:
            gate["ok"] = False
            gate["reason"] = "no rollout reward diagnostics to check the dead-rollout limit"
        return gate
    dead = diagnostics["rollout/reward_std"] == 0
    fraction = float(dead.mean())
    gate["n_rollouts"] = len(diagnostics)
    gate["dead_rollout_fraction"] = fraction
    if dead.any():
        gate["first_dead_timestep"] = int(diagnostics.loc[dead, "timestep"].iloc[0])
    if limit is not None and fraction > limit:
        gate["ok"] = False
        gate["reason"] = (
            f"dead_rollout_fraction={fraction:.4f} exceeds "
            f"max_dead_rollout_fraction={limit:.4f} "
            f"(first dead timestep {gate['first_dead_timestep']})"
        )
    return gate


def merge_resumed_diagnostics(
    previous: pd.DataFrame | None, current: pd.DataFrame | None, *, resumed_at: int
) -> pd.DataFrame | None:
    """Join the diagnostics of a resumed attempt to those of the checkpoint it resumed from.

    A resumed attempt writes diagnostics only for the steps it trained, so the dead-rollout limit would
    judge a partial history, or fail closed when no step remained. Rows of the earlier attempt past the
    checkpoint were trained again and are dropped.

    Args:
        previous: Diagnostics of the attempt that wrote the resume checkpoint, or ``None``.
        current: Diagnostics written by this attempt, or ``None`` when it trained no step.
        resumed_at: ``num_timesteps`` of the resume checkpoint.

    Returns:
        The combined timeline ordered earlier attempt first, or ``None`` when neither side has rows.
    """
    parts = []
    if previous is not None and not previous.empty and "timestep" in previous.columns:
        parts.append(previous[previous["timestep"] <= resumed_at])
    if current is not None and not current.empty:
        parts.append(current)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def classify_zero_trade_cause(
    n_trades: int,
    entry_state: dict[str, Any] | None = None,
    entry_diag: dict[str, Any] | None = None,
) -> str | None:
    """Label why a zero-trade replay produced no trades, from the funnel counters.

    Args:
        n_trades: Completed trade count of the replay.
        entry_state: Entry state-machine counters of the replay, or ``None``.
        entry_diag: Entry diagnostic counters of the replay, or ``None``.

    Returns:
        ``None`` when the replay traded; otherwise the label of the first failed funnel stage, such as
        ``FSM_ARMING_FAILURE``, ``FAIL_ENTRY_PATH``, ``FAIL_EXECUTION_GATE``, ``RISK_COLLAPSE``, or ``FAIL_POLICY_COLLAPSE``.
    """
    if n_trades > 0:
        return None
    state = entry_state or {}
    diag = entry_diag or {}
    if bool(state.get("entry_state_machine", False)):
        candidates = int(state.get("candidate_created", 0))
        armed = int(state.get("armed_bars", 0))
        requested = int(state.get("trigger_requested", 0))
        refused = int(state.get("trigger_refused", 0))
        entered = int(state.get("entered", 0))
        closed = int(state.get("closed", 0))
        if candidates == 0:
            return "FAIL_ENTRY_PATH"
        if armed == 0:
            return "FSM_ARMING_FAILURE"
        if requested == 0:
            return "FAIL_POLICY_COLLAPSE"
        if refused > 0:
            return "FAIL_EXECUTION_GATE"
        if entered > 0 and closed == 0:
            return "EXECUTION_FAILURE"
    hold_risk_floor = int(diag.get("hold_risk_floor", 0))
    other_holds = max(
        (
            int(value)
            for key, value in diag.items()
            if key.startswith("hold_") and key != "hold_risk_floor"
        ),
        default=0,
    )
    if hold_risk_floor > 0 and hold_risk_floor >= other_holds:
        return "RISK_COLLAPSE"
    rejected_sl = int(diag.get("rejected_sl", 0))
    rejected_rr = int(diag.get("rejected_rr", 0))
    if rejected_sl > 0 and rejected_sl >= rejected_rr:
        return "STOP_GEOMETRY_FAILURE"
    if rejected_rr > rejected_sl:
        return "TARGET_GEOMETRY_FAILURE"
    return "FAIL_POLICY_COLLAPSE"


__all__ = ["assess_train_activity", "classify_zero_trade_cause", "merge_resumed_diagnostics"]
