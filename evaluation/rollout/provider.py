"""Adapt backend-neutral decisions to actions accepted by an environment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from decisioning.contracts import Decision, DecisionInput, DecisionProvider, to_policy_action


def make_provider_action_fn(
    provider: DecisionProvider,
    *,
    input_schema_version: str,
    deterministic: bool = True,
    continuous_actions: bool = False,
    strategy_actions: bool = False,
    decision_callback: Callable[[Decision], None] | None = None,
) -> Callable[[dict[str, Any]], int | float | np.ndarray[Any, Any]]:
    """Return the action callable used by generic evaluation rollouts.

    The provider returns named semantic actions. This boundary restores the
    environment's established scalar or coordinate-vector representation.

    Args:
        provider: Decision provider that maps observations to actions.
        input_schema_version: Schema version the observations must match.
        deterministic: Whether to enable or require the deterministic.
        continuous_actions: Whether to enable or require the continuous actions.
        strategy_actions: Whether to enable or require the strategy actions.
        decision_callback: Optional receiver for the typed result from this inference.

    Returns:
        Callable that maps an observation to an action for the rollout.
    """

    def action_fn(observation: dict[str, Any]) -> int | float | np.ndarray[Any, Any]:
        """Predict and adapt one semantic decision to the environment action shape.

        Args:
            observation: Current observation supplied to the policy or environment.

        Returns:
            Action for the observation, shaped as the configured action space requires.
        """
        decision = provider.predict(
            DecisionInput(observation=observation, schema_version=input_schema_version),
            deterministic=deterministic,
        )
        if decision_callback is not None:
            decision_callback(decision)
        action = to_policy_action(decision)
        if strategy_actions:
            return np.asarray(action, dtype=np.float32).reshape(-1)
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if continuous_actions:
            return float(values[0])
        return int(values[0])

    return action_fn


__all__ = ["make_provider_action_fn"]
