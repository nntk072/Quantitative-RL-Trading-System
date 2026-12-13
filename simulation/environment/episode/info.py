"""Focused simulation transition service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.context.trade_setup_candidates import (
    TradeSetupEventIdentity,
    trade_setup_event_identity_record,
)
from trading.account import account_state_snapshot

from ..entry_diagnostics import _previous_session_audit
from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase


class StepInfoRuntimeMixin(RuntimeMixinBase):
    """Build info fields describing the just-completed environment transition."""

    _decision_action: dict[str, float]
    _previous_constraint_ratios: dict[str, float]
    _selected_trade_setup_event_identity: TradeSetupEventIdentity | None
    _entry_rejection_order_id: str | None
    _last_action_trade_setup_candidate_id: int | None
    _last_action_trade_setup_eligible: bool | None
    _position_direction_at_decision: int
    _position_id_at_decision: str | None
    _pending_order_id_at_decision: str | None
    trade_setup_actions: bool
    action_schema: Any

    def _build_step_info(
        self,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        valuation_time: Any,
        reward_parts: dict[str, float],
        entry_funnel: dict[str, int],
        entry_machine: Any,
        entry_state_for_action: str | None,
        action: int,
        done: bool,
    ) -> tuple[dict[str, np.ndarray[Any, Any]] | None, str, dict[str, Any]]:
        """Build the step's pre-advance observation, close reason and ``info`` mapping.

        The observation is returned only when the post-advance rebuild will not run; otherwise it is
        discarded and ``None`` is returned. The close reason is the ``reason`` of the last trade-log
        row at this bar that is not an open, rejection or stop update. When an entry was refused and
        not yet logged, a ``reject`` row is appended to the trade log.

        Args:
            bar: Current market bar.
            feat_row: Feature values for the current bar.
            bar_time: Start time of the current bar.
            valuation_time: Time at which the step's equity is valued.
            reward_parts: Reward components by name.
            entry_funnel: Entry funnel indicators of this step.
            entry_machine: Entry state machine, or ``None``.
            entry_state_for_action: Entry state when the action was decoded.
            action: Direction selected after environment eligibility and risk gates.
            done: Whether the episode terminated on this step.

        Returns:
            ``(observation or None, close_reason, info)``.
        """
        # The pre-advance observation is only returned when the post-advance
        # rebuild in _resolve_step_end will not run; otherwise it is discarded.
        obs = None if self._next_observation_rebuilds() else self._get_observation()
        close_reason = ""
        if self.trade_log:
            last_trade = self.trade_log[-1]
            if last_trade.get("bar") == self.step_idx and last_trade.get("type") not in (
                "open",
                "reject",
                "sl_update",
            ):
                close_reason = str(last_trade.get("reason") or "")
        step_delta = getattr(self, "_step_timedelta_cache", None)
        if step_delta is None or step_delta[0] != self._minutes_per_step:
            step_delta = (self._minutes_per_step, pd.Timedelta(minutes=self._minutes_per_step))
            self._step_timedelta_cache = step_delta
        dt_cache = getattr(self, "_decision_time_cache", None)
        if (
            dt_cache is not None
            and dt_cache[0] == bar_time
            and dt_cache[1] == self._minutes_per_step
        ):
            decision_time = dt_cache[2]
        else:
            decision_time = pd.Timestamp(bar_time) + step_delta[1]
            self._decision_time_cache = (bar_time, self._minutes_per_step, decision_time)
        # Same boolean as a full scan; the matching rejection is normally recent,
        # so search from the end and stop at the first match.
        pending_rejection_already_logged = self._entry_rejection_order_id is not None and any(
            event.get("type") == "reject"
            and event.get("order_id") == self._entry_rejection_order_id
            for event in reversed(self.trade_log)
        )
        if (
            self._entry_rejection_reason
            and not self._opened_this_step
            and not pending_rejection_already_logged
        ):
            selected_setup = self._selected_trade_setup if self.trade_setup_actions else None
            self.trade_log.append(
                {
                    "type": "reject",
                    "decision_id": self._entry_rejection_decision_id or self._current_decision_id,
                    "entry_rejection_reason": self._entry_rejection_reason,
                    **(
                        {"order_id": self._entry_rejection_order_id}
                        if self._entry_rejection_order_id is not None
                        else {}
                    ),
                    "direction": int(action),
                    "bar": self.step_idx,
                    "time": bar_time,
                    "decision_bar_time": bar_time,
                    "decision_time": decision_time,
                    **(
                        {
                            "trade_setup_candidate_id": int(selected_setup.candidate_id),
                            **trade_setup_event_identity_record(
                                self._selected_trade_setup_event_identity
                            ),
                        }
                        if selected_setup is not None
                        else {}
                    ),
                    **(
                        _previous_session_audit(self.strategy, feat_row, float(bar.close))
                        if feat_row is not None
                        else {}
                    ),
                    **({"entry_state": entry_machine.state} if entry_machine is not None else {}),
                    **self._decision_action,
                }
            )
        info: dict[str, Any] = {
            "decision_id": self._current_decision_id,
            "decision_time": decision_time,
            "decision_bar_time": bar_time,
            "action": int(action),
            "execution_type": str(self._selected_entry_execution),
            "limit_offset_atr": float(self._selected_limit_offset_atr),
            "limit_ttl_bars": int(self._selected_limit_ttl_bars),
            "position_direction_at_decision": self._position_direction_at_decision,
            "position_id_at_decision": self._position_id_at_decision,
            "pending_order_id_at_decision": self._pending_order_id_at_decision,
            "equity": self.account.equity,
            "valuation_time": valuation_time,
            "position": self.position is not None,
            "position_direction": 0 if self.position is None else int(self.position.direction),
            "close_reason": close_reason,
            "reward_parts": reward_parts,
            "entry_rejection_reason": self._entry_rejection_reason,
            **{f"entry_{k}": v for k, v in self._entry_diag.items()},
            # Derived, never stored, so it cannot drift from the buckets.
            "entry_rejected_total": sum(
                v for k, v in self._entry_diag.items() if k.startswith("rejected_")
            ),
            "entry_funnel": entry_funnel,
        }
        event_identity = self._selected_trade_setup_event_identity
        info.update(trade_setup_event_identity_record(event_identity))
        if self.trade_setup_actions:
            info.update(
                {
                    "trade_setup_action_schema_version": str(self.action_schema.version),
                    "trade_setup_candidate_id": self._last_action_trade_setup_candidate_id,
                    "trade_setup_eligible": self._last_action_trade_setup_eligible,
                    "trade_setup_selected_idea": (
                        "no_trade"
                        if self._last_action_trade_setup_candidate_id == 0
                        else (
                            ""
                            if self._selected_trade_setup is None
                            else str(self._selected_trade_setup.idea)
                        )
                    ),
                    "trade_setup_selected_timeframe": (
                        ""
                        if self._selected_trade_setup is None
                        or self._selected_trade_setup.setup_timeframe is None
                        else str(self._selected_trade_setup.setup_timeframe)
                    ),
                    "trade_setup_selected_direction": (
                        0
                        if self._selected_trade_setup is None
                        else int(self._selected_trade_setup.direction)
                    ),
                }
            )
            info.update(self._decision_action)
        if self.repeated_payout_policy:
            info.update(
                {
                    "trading_policy_mode": self.trading_policy.mode,
                    "daily_loss": float(self.account.canonical_daily_loss()),
                    "daily_floor": float(
                        self.account.daily_floor(self.guardrails.daily_limit_for(self.account))
                    ),
                    "remaining_daily_capacity": float(
                        self.account.remaining_daily_capacity(
                            self.guardrails.daily_limit_for(self.account)
                        )
                    ),
                    "remaining_account_capacity": float(
                        self.account.remaining_account_capacity(
                            self.guardrails.max_loss_floor_for(self.account)
                        )
                    ),
                    "cumulative_payouts": float(self.cumulative_payouts),
                    "total_economic_value": float(self.account.equity + self.cumulative_payouts),
                    "cycle_count": int(self.cycle_count),
                    "cycle_successes": int(self.cycle_successes),
                    "cycle_failures": int(self.cycle_failures),
                    "requested_risk_usd": float(self._last_requested_risk_usd),
                    "approved_risk_usd": float(self._last_approved_risk_usd),
                    "execution_reserve_usd": float(self._last_execution_reserve_usd),
                }
            )
        constraint_ratios = {
            "daily": (
                self.account.canonical_daily_loss() / self.guardrails.daily_limit_for(self.account)
                if self.guardrails.daily_limit_for(self.account) > 0.0
                else 0.0
            ),
            "max_loss": (
                self.guardrails.max_drawdown_from_reference(self.account)
                / self.guardrails.max_loss_limit_for(self.account)
                if self.guardrails.max_loss_limit_for(self.account) > 0.0
                else 0.0
            ),
            "trailing": (
                self.account.trailing_drawdown_pct() / self.guardrails.trailing_dd_limit
                if self.guardrails.trailing_dd_limit > 0.0
                else 0.0
            ),
        }
        current_breach = (
            self.breach_events[-1]
            if self.breach_events and self.breach_events[-1].get("time") == decision_time
            else None
        )
        breach_reason = "" if current_breach is None else str(current_breach.get("reason", ""))
        daily_breach = breach_reason == "daily_loss"
        max_loss_breach = breach_reason == "max_drawdown"
        trailing_breach = breach_reason == "trailing_dd"
        info["constraints"] = {
            "daily_ratio": float(constraint_ratios["daily"]),
            "max_loss_ratio": float(constraint_ratios["max_loss"]),
            "max_drawdown_mode": self.guardrails.max_drawdown_mode,
            "max_loss_floor": float(self.guardrails.max_loss_floor_for(self.account)),
            "max_drawdown_from_reference": float(
                self.guardrails.max_drawdown_from_reference(self.account)
            ),
            "trailing_ratio": float(constraint_ratios["trailing"]),
            "daily_cost": max(
                0.0, constraint_ratios["daily"] - self._previous_constraint_ratios["daily"]
            )
            + float(daily_breach),
            "max_loss_cost": max(
                0.0,
                constraint_ratios["max_loss"] - self._previous_constraint_ratios["max_loss"],
            )
            + float(max_loss_breach),
            "trailing_cost": max(
                0.0,
                constraint_ratios["trailing"] - self._previous_constraint_ratios["trailing"],
            )
            + float(trailing_breach),
            "daily_breach": daily_breach,
            "max_loss_breach": max_loss_breach,
            "trailing_breach": trailing_breach,
            "breach_reason": breach_reason,
            "previous_daily_ratio": self._previous_constraint_ratios["daily"],
            "previous_max_loss_ratio": self._previous_constraint_ratios["max_loss"],
            "previous_trailing_ratio": self._previous_constraint_ratios["trailing"],
        }
        session_id = None
        session_ids = getattr(self, "_session_ids_arr", None)
        if session_ids is not None and 0 <= int(self.step_idx) < len(session_ids):
            session_id = int(session_ids[int(self.step_idx)])
        info["account_state_snapshot"] = account_state_snapshot(
            self.account,
            valuation_time=valuation_time,
            decision_time=decision_time,
            session_id=session_id,
            daily_loss_limit_usd=self.guardrails.daily_limit_for(self.account),
            soft_daily_loss_limit_usd=self.guardrails.soft_daily_limit_for(self.account),
            max_loss_limit_usd=self.guardrails.max_loss_limit_for(self.account),
            max_loss_floor_equity=self.guardrails.max_loss_floor_for(self.account),
            max_drawdown_mode=self.guardrails.max_drawdown_mode,
            max_drawdown_from_reference_usd=self.guardrails.max_drawdown_from_reference(
                self.account
            ),
            soft_max_loss_limit_usd=self.guardrails.soft_max_loss_limit_for(self.account),
            trailing_drawdown_limit_usd=float(self.guardrails.trailing_dd_limit),
            soft_trailing_drawdown_limit_usd=float(self.guardrails.soft_trailing_dd_limit),
            risk_per_trade_limit_usd=self.guardrails.risk_per_trade_limit_for(self.account),
            position=self.position,
            pending_order=getattr(self, "_pending_entry_order", None),
            cumulative_payouts=float(getattr(self, "cumulative_payouts", 0.0)),
            cycle_count=int(getattr(self, "cycle_count", 1)),
            breach_reason=breach_reason,
            trade_event_count=len(self.trade_log),
            contract_size=float(self.broker.contract_size),
            point_value=float(self.broker.cost_model.point_value),
        )
        self._previous_constraint_ratios = constraint_ratios
        if entry_machine is not None:
            info["entry_state"] = entry_machine.state
            info["entry_state_action"] = entry_state_for_action
        prior_open = self._prior_open_payload()
        if prior_open is not None:
            info["prior_open"] = prior_open
        risk_u = self._decision_action.get("risk_u")
        if isinstance(risk_u, (int, float)) and np.isfinite(risk_u):
            info["risk_u"] = float(risk_u)
        return obs, close_reason, info


__all__ = ["StepInfoRuntimeMixin"]
