"""Focused simulation transition service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.context.trade_setup_candidates import trade_setup_event_is_current
from simulation.entry_state import EntryCandidate

from ..market_view import FeatureRow
from ..mixin_base import RuntimeMixinBase


class ActionIntentRuntimeMixin(RuntimeMixinBase):
    """Translate decoded actions into entry intent and setup context."""

    _decision_action: dict[str, float]

    def _prepare_action_intent(
        self,
        action: int | float | np.ndarray[Any, Any],
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        session_id: int,
        fill_idx: int,
        pending_order: dict[str, Any] | None,
    ) -> tuple[Any, str | None, int, float, float, str, EntryCandidate | None]:
        """Decode the action and apply entry gating, returning the final entry intent.

        Decodes the action, then forces a hold (and a ``_reject`` bucket where one applies) in
        this order: the entry state machine is not ARMED or is IN_POSITION; a pending resting
        order exists (a stale limit order whose source setup is no longer current is ignored so a
        replacement can be submitted); the next bar starts a new session under overnight
        blocking; the strategy-action open blackout, session entry cap or post-close cooldown;
        an unconfirmed manipulation side; a scheduled fill that is not a NY bar with a same-session
        follow-up bar; and the strategy entry gate. An ARMED candidate skips the fresh-action
        gate except the previous-session premium/discount check.

        Args:
            action: Raw policy action.
            feat_row: Feature values for the decision bar.
            bar_time: Start time of the decision bar.
            session_id: Session id of the decision bar.
            fill_idx: Bar index at which the order is scheduled to fill.
            pending_order: Resting or scheduled order, if any; its source-setup validity is
                annotated in place for limit orders.

        Returns:
            ``(entry_machine, entry_state_for_action, direction, risk_frac, rr_ratio, tp_mode,
            entry_candidate)``; ``direction`` is ``0`` when the entry is held or refused.
        """
        self._note_session_open(session_id, feat_row)
        if not self.trade_setup_actions:
            self._arm_po3_confirm(session_id)
        intent_pending_order = pending_order
        if pending_order is not None and pending_order.get("order_type") == "limit":
            selected = pending_order.get("selected", {})
            if selected.get("_selected_trade_setup") is not None:
                setup_is_current, setup_reason = trade_setup_event_is_current(
                    selected.get("_selected_trade_setup_event_identity"), feat_row
                )
                pending_order["_source_setup_validity_at_current_row"] = (
                    setup_is_current,
                    setup_reason,
                )
                if not setup_is_current:
                    # The constraint phase records/cancels the old order with
                    # account/session priority. Decode this row's action as a
                    # fresh intent so a replacement setup can be submitted.
                    intent_pending_order = None
        entry_machine = self.entry_state_machine
        entry_state_for_action = (
            entry_machine.state
            if entry_machine is not None and not self.trade_setup_actions
            else None
        )
        discrete_action, risk_frac, rr_ratio, tp_mode = self._decode_action(action, feat_row)
        self._selected_tp_mode = tp_mode
        entry_candidate: EntryCandidate | None = None
        if entry_machine is not None and not self.trade_setup_actions:
            action_requested = self._entry_action_requested(discrete_action)
            if entry_state_for_action in ("FLAT", "CANDIDATE"):
                if action_requested:
                    self._reject("entry_state_not_armed")
                discrete_action = 0
                risk_frac = 0.0
            elif entry_state_for_action == "IN_POSITION":
                discrete_action = 0
                risk_frac = 0.0
            elif action_requested:
                entry_candidate = entry_machine.request_trigger()
                if entry_candidate is not None:
                    self._trigger_requested_this_step = True
                    discrete_action = entry_candidate.direction
                    self._decision_action["action_direction"] = float(entry_candidate.direction)
                else:
                    discrete_action = 0
                    risk_frac = 0.0
            else:
                discrete_action = 0
                risk_frac = 0.0

        if intent_pending_order is not None:
            if discrete_action != 0:
                self._reject("entry_pending")
            discrete_action = 0
            risk_frac = 0.0
            entry_candidate = None

        # Replay warmup: bars before the scored start only build state, so no entry is taken.
        if discrete_action != 0 and self.step_idx < self.entry_not_before_index:
            discrete_action = 0
            risk_frac = 0.0
            self._reject("warmup_no_entry")
        # Apply session and order constraints before strategy validation.
        # Suppress new entries on the last bar of a session (overnight block
        # just closed a position or would have if there was one).
        entering_new_session = self.block_overnight and self._is_ny_session_boundary()
        if entering_new_session and discrete_action != 0:
            # Counting only when an entry was actually requested keeps this a
            # true funnel: a plain hold is not a rejection.
            discrete_action = 0
            if self.strategy_actions:
                self._reject("overnight_boundary")
        # Session entry cap + post-close cooldown (trader / strategy actions).
        if self.entry_rules_active and discrete_action != 0:
            if self._in_open_blackout(session_id):
                discrete_action = 0
                risk_frac = 0.0
                self._reject("open_blackout")
            elif (cap := self._session_cap(session_id)) > 0 and self._session_entry_counts.get(
                session_id, 0
            ) >= cap:
                discrete_action = 0
                risk_frac = 0.0
                self._reject("session_cap")
            elif self.entry_cooldown_bars > 0 and self.step_idx < self._cooldown_until_bar:
                discrete_action = 0
                risk_frac = 0.0
                self._reject("entry_cooldown")

        if self.strategy_actions and not self.trade_setup_actions:
            discrete_action, risk_frac = self._lock_unconfirmed_side(
                discrete_action,
                feat_row,
                risk_frac,
                entry_candidate=entry_candidate,
            )

        if self.block_overnight and discrete_action != 0 and fill_idx < self._n_bars:
            fill_ny_pos = int(
                np.searchsorted(np.asarray(self._ny_indices, dtype=np.int64), int(fill_idx))
            )
            has_ny_fill = (
                fill_ny_pos < len(self._ny_indices)
                and int(self._ny_indices[fill_ny_pos]) == fill_idx
            )
            has_same_session_followup = False
            if has_ny_fill and fill_ny_pos + 1 < len(self._ny_indices):
                next_ny_idx = int(self._ny_indices[fill_ny_pos + 1])
                fill_session = (
                    int(self._session_ids_arr[fill_idx])
                    if self._session_ids_arr is not None
                    else session_id
                )
                next_session = (
                    int(self._session_ids_arr[next_ny_idx])
                    if self._session_ids_arr is not None
                    else fill_session
                )
                has_same_session_followup = fill_session == next_session
            if not has_ny_fill or not has_same_session_followup or fill_session != session_id:
                discrete_action = 0
                risk_frac = 0.0
                if self.strategy_actions:
                    self._reject("overnight_boundary")

        # A stored, armed candidate has already passed causal setup checks.
        # Revalidate only fresh actions; session levels are order references,
        # not a universal breakout rule.
        if discrete_action != 0:
            if self.trade_setup_actions:
                gate_ok = True
            elif entry_machine is None or entry_state_for_action != "ARMED":
                gate_ok = self.strategy.validate_entry(
                    direction=discrete_action,
                    row=feat_row,
                )
            else:
                gate_ok = True
                if bool(getattr(self.strategy, "previous_session_pd_gate", False)):
                    pd_eligible = self.strategy.previous_session_pd_eligible
                    gate_ok = bool(pd_eligible(feat_row, discrete_action))
            if not gate_ok:
                rejected_direction = discrete_action
                discrete_action = 0
                risk_frac = 0.0
                if self.strategy_actions:
                    reason_getter = getattr(self.strategy, "entry_rejection_reason", None)
                    reject_reason = (
                        str(reason_getter(direction=rejected_direction, row=feat_row))
                        if callable(reason_getter)
                        else "entry_gate"
                    )
                    self._reject(reject_reason)

        return (
            entry_machine,
            entry_state_for_action,
            discrete_action,
            risk_frac,
            rr_ratio,
            tp_mode,
            entry_candidate,
        )


__all__ = ["ActionIntentRuntimeMixin"]
