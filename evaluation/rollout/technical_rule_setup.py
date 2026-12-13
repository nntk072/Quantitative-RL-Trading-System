"""Deterministic EMA/MACD/RSI rule mapped into eligible setup actions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from decisioning.trade_setup import (
    NO_TRADE_ID,
    TRADE_SETUP_CANDIDATES,
    TRADE_SETUP_CATEGORY_COUNT,
    TradeSetupActionSchema,
    trade_setup_center,
)


class TechnicalRuleSetupPolicy:
    """Apply a causal technical direction only to an eligible setup candidate."""

    def __init__(
        self,
        action_schema: TradeSetupActionSchema,
        *,
        signals: Sequence[float] | np.ndarray[Any, Any],
        first_bar_index: int,
        normalized_risk: float = 0.5,
    ) -> None:
        """Build a fixed rule policy over a validated setup-action schema.

        Args:
            action_schema: Validated action-coordinate schema for the environment.
            signals: Causal direction signals aligned to the evaluation bars.
            first_bar_index: Index of the first observation available to the policy.
            normalized_risk: Risk coordinate in the inclusive range from zero to one.

        Raises:
            TypeError: If ``first_bar_index`` is not an integer.
            ValueError: If the action schema lacks the trade-setup or risk coordinates, the signals
                are empty, non-finite, or not -1, 0, or 1, ``first_bar_index`` does not point to a
                signal, or normalized risk is outside [0, 1].
        """
        if "trade_setup" not in action_schema.names or "risk" not in action_schema.names:
            raise ValueError("action schema must contain trade_setup and risk coordinates")
        if isinstance(first_bar_index, bool) or not isinstance(first_bar_index, int):
            raise TypeError("first_bar_index must be an integer")
        values = np.asarray(signals, dtype=np.float64)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("signals must be a non-empty finite one-dimensional sequence")
        if not np.isin(values, (-1.0, 0.0, 1.0)).all():
            raise ValueError("signals must contain only -1, 0, or 1")
        if not 0 <= first_bar_index < len(values):
            raise ValueError("first_bar_index must point to a signal")
        if (
            isinstance(normalized_risk, bool)
            or not np.isfinite(normalized_risk)
            or not 0.0 <= normalized_risk <= 1.0
        ):
            raise ValueError("normalized_risk must be finite and in [0, 1]")

        self.action_schema = action_schema
        self._signals = values
        self._first_bar_index = first_bar_index
        self._bar_index = first_bar_index
        self.normalized_risk = float(normalized_risk)
        self._setup_index = action_schema.names.index("trade_setup")
        self._risk_index = action_schema.names.index("risk")
        self._action = np.zeros(action_schema.width, dtype=np.float32)
        self._action[self._risk_index] = np.float32(2.0 * normalized_risk - 1.0)
        if action_schema.has_entry_execution:
            self._action[action_schema.indices["entry_execution"]] = np.float32(-0.5)
            self._action[action_schema.indices["limit_offset_atr"]] = np.float32(-1.0)
            self._action[action_schema.indices["limit_ttl_bars"]] = np.float32(-1.0)

    def __call__(self, observation: dict[str, Any]) -> np.ndarray[Any, Any]:
        """Emit the first eligible candidate matching the current technical signal.

        Args:
            observation: Current observation supplied to the rollout policy.

        Returns:
            The result required by the caller.

        Raises:
            IndexError: If the technical-rule signal sequence is exhausted.
            ValueError: If the observation lacks a finite ``trade_setup_mask`` of the expected
                shape, or NO_TRADE is not eligible.
        """
        if self._bar_index >= len(self._signals):
            raise IndexError("technical-rule signal sequence is exhausted")
        if "trade_setup_mask" not in observation:
            raise ValueError("observation is missing trade_setup_mask")
        mask = np.asarray(observation["trade_setup_mask"], dtype=np.float32).reshape(-1)
        if mask.shape != (TRADE_SETUP_CATEGORY_COUNT,):
            raise ValueError(
                f"trade_setup_mask has shape {mask.shape}, expected {(TRADE_SETUP_CATEGORY_COUNT,)}"
            )
        if not np.isfinite(mask).all():
            raise ValueError("trade_setup_mask must contain only finite values")
        if mask[NO_TRADE_ID] <= 0.0:
            raise ValueError("NO_TRADE must remain eligible")

        direction = int(self._signals[self._bar_index])
        self._bar_index += 1
        selected_id = NO_TRADE_ID
        if direction:
            selected_id = next(
                (
                    candidate.candidate_id
                    for candidate in TRADE_SETUP_CANDIDATES[1:]
                    if candidate.direction == direction and mask[candidate.candidate_id] > 0.0
                ),
                NO_TRADE_ID,
            )
        action = self._action.copy()
        action[self._setup_index] = np.float32(trade_setup_center(selected_id))
        return action

    def metadata(self) -> dict[str, Any]:
        """Return fixed rule settings and permitted decision-time information.

        Returns:
            The validated metadata required by the caller.
        """
        return {
            "policy_id": "ema_macd_rsi_setup_v1",
            "baseline_tier": "tier_1_deterministic_technical_rule",
            "policy_action_mode": "deterministic",
            "permitted_information": [
                "causal_ema_macd_rsi_signal_from_close_through_current_bar",
                "current_observation.trade_setup_mask",
            ],
            "training_performed": False,
            "selection_or_tuning_performed": False,
            "action_schema": self.action_schema.to_dict(),
            "first_action_bar_index": self._first_bar_index,
            "indicator_parameters": {
                "ema_fast": 12,
                "ema_slow": 26,
                "macd_fast": 12,
                "macd_slow": 26,
                "macd_signal": 9,
                "rsi_period": 14,
                "rsi_overbought": 70.0,
                "rsi_oversold": 30.0,
            },
            "normalized_risk": self.normalized_risk,
            "setup_selection": "first eligible stable candidate ID matching signal direction",
            "no_trade_when": "signal is neutral or no eligible candidate matches direction",
            "entry_execution": (
                "market" if self.action_schema.has_entry_execution else "market_default"
            ),
            "execution_and_risk_controls": "delegated to shared evaluation environment",
        }


class TechnicalRuleSetupRolloutModel:
    """Expose the fixed technical rule through the trained-policy rollout API."""

    def __init__(self, policy: TechnicalRuleSetupPolicy) -> None:
        """Wrap the technical policy with the shared rollout model interface.

        Args:
            policy: Wrapped rollout policy implementation.
        """
        self._policy = policy

    @property
    def policy(self) -> TechnicalRuleSetupRolloutModel:
        """Return this adapter as the policy-compatible rollout object.

        Returns:
            The result required by the caller.
        """
        return self

    @property
    def hybrid_action_coordinates(self) -> tuple[str, ...]:
        """Return action-coordinate names expected by the policy.

        Returns:
            The result values defined by this operation.
        """
        return self._policy.action_schema.names

    @property
    def policy_metadata(self) -> dict[str, Any]:
        """Return metadata describing the wrapped deterministic policy.

        Returns:
            The validated metadata required by the caller.
        """
        return self._policy.metadata()

    def predict(
        self, observation: dict[str, Any], *, deterministic: bool = True
    ) -> tuple[np.ndarray[Any, Any], None]:
        """Predict one action and return the standard absent-state value.

        Args:
            observation: Current observation supplied to the rollout policy.
            deterministic: Whether action selection is requested to be deterministic.

        Returns:
            The result values defined by this operation.
        """
        del deterministic
        return self._policy(observation), None
