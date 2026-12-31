from __future__ import annotations

from fractions import Fraction
from typing import Any

import pandas as pd

from features.context.trade_setup_candidates import (
    active_trade_setup_candidates,
    trade_setup_event_identity_record,
)
from simulation.entry_state import EntryCandidate
from trading.execution import TRADE_CASHFLOW_SCHEMA_VERSION, Broker, Position

from ..entry_diagnostics import _previous_session_audit
from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase


def _open_commission_fields(broker: Broker, position: Position) -> dict[str, float | int]:
    """Return the exact policy entry-side fee fields for an open-trade record.

    Args:
        broker: Broker carrying the active asset and fee policy.
        position: Open position with recorded entry and exit fee totals.

    Returns:
        Commission fields for the open-trade record.
    """
    if broker.asset_class != "futures":
        return {
            "commission_per_lot": float(broker.cost_model.commission_per_lot),
            "entry_commission": float(broker.cost_model.total_cost(position.size)),
        }
    profile = broker.futures_execution_profile
    if profile is None:
        raise ValueError("futures open record requires its execution profile")
    round_trip_cents = profile.policy.round_trip_fee_per_contract_cents
    entry_cents_per_contract = round_trip_cents // 2
    exit_cents_per_contract = round_trip_cents - entry_cents_per_contract
    contracts_per_lot = Fraction(
        profile.mapping.contracts_per_lot_num, profile.mapping.contracts_per_lot_den
    )
    return {
        "commission_per_lot": float(Fraction(entry_cents_per_contract, 100) * contracts_per_lot),
        "entry_commission": position.futures_entry_fee_cents_total / 100.0,
        "futures_round_trip_fee_cents_per_contract": round_trip_cents,
        "futures_round_trip_fee_cents_total": (
            position.futures_entry_fee_cents_total + position.futures_exit_fee_cents_total
        ),
        "futures_entry_fee_cents": position.futures_entry_fee_cents_total,
        "futures_exit_fee_cents": position.futures_exit_fee_cents_total,
        "futures_exit_commission_per_lot": float(
            Fraction(exit_cents_per_contract, 100) * contracts_per_lot
        ),
    }


class TradeEntryRecordRuntimeMixin(RuntimeMixinBase):
    """Append an open-trade record with entry, sizing, and setup context."""

    def _append_open_trade(
        self,
        *,
        discrete_action: int,
        risk_frac: float,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        session_id: int,
        fill_time: Any,
        sl_price: float | None,
        tp_price: float | None,
        placed: Any,
        entry_price: float,
        entry_equity: float,
        execution_meta: dict[str, Any],
        entry_candidate: EntryCandidate | None,
        fill_bar_idx: int | None,
        order_submission_time: Any | None,
        decision_bar_idx: int | None,
        signal_bar: int,
        signal_time: pd.Timestamp,
        entry_level: str | None,
        sweep_delay: float,
        order_id: str | None = None,
    ) -> None:
        """Append the ``open`` event for the position that was just filled to the trade log.

        The event carries the decision and order identity, requested and approved risk, planned
        stop and target levels, execution metadata, entry setup identity and supporting candidates.
        Requires an open position.

        Args:
            discrete_action: Decoded direction.
            risk_frac: Risk fraction used for sizing.
            bar: Decision bar.
            feat_row: Feature row of the decision bar.
            bar_time: Start time of the decision bar.
            session_id: Session id of the decision bar.
            fill_time: Time of the entry fill.
            sl_price: Stop price, or ``None``.
            tp_price: Primary target price, or ``None``.
            placed: Placed structural exits, or ``None``.
            entry_price: Price at which the position was opened.
            entry_equity: Account equity at entry.
            execution_meta: Tick execution fields recorded on the event.
            entry_candidate: Entry candidate that triggered the entry, if any.
            fill_bar_idx: Bar index of the fill.
            order_submission_time: Time the order was submitted.
            decision_bar_idx: Bar index of the decision.
            signal_bar: Bar index of the signal.
            signal_time: Time of the signal.
            entry_level: Matched liquidity level name, or ``None``.
            sweep_delay: Seconds since that level was crossed; NaN when unmatched.
            order_id: Pending order identity, when the entry came from a resting order.
        """
        assert self.position is not None
        selected_setup = self._selected_trade_setup if self.trade_setup_actions else None
        primary_id = int(selected_setup.candidate_id) if selected_setup is not None else None
        supporting = [
            f"{candidate.idea}@{candidate.setup_timeframe}:{'long' if candidate.direction == 1 else 'short'}"
            for candidate in active_trade_setup_candidates(feat_row)
            if selected_setup is None or candidate.candidate_id != primary_id
        ]
        if selected_setup is not None:
            setup_identity = {
                "trade_setup_candidate_id": primary_id,
                "trade_setup_schema_version": self.action_schema.version,
                "trade_setup_decision_time": self.position.trade_setup_decision_time,
            }
            setup_identity.update(
                trade_setup_event_identity_record(self._selected_trade_setup_event_identity)
            )
        else:
            setup_identity = {}
        commission_fields = _open_commission_fields(self.broker, self.position)

        self.trade_log.append(
            {
                "type": "open",
                "decision_id": self._current_decision_id,
                **({} if order_id is None else {"order_id": order_id}),
                "position_id": self.position.position_id,
                "requested_risk_usd": float(self._last_requested_risk_usd),
                "approved_risk_usd": float(self._last_approved_risk_usd),
                "execution_reserve_usd": float(self._last_execution_reserve_usd),
                "modeled_stop_risk_usd": float(self.position.planned_risk_usd or 0.0),
                "strategy": self.strategy.name,
                "variant_id": str(getattr(self.strategy, "variant_id", self.strategy.name)),
                "direction": discrete_action,
                "cashflow_schema_version": TRADE_CASHFLOW_SCHEMA_VERSION,
                "contract_size": float(self.broker.contract_size),
                "point_value": float(self.broker.cost_model.point_value),
                **commission_fields,
                **setup_identity,
                "primary_idea": selected_setup.idea if selected_setup is not None else "",
                "primary_setup_timeframe": (
                    selected_setup.setup_timeframe if selected_setup is not None else ""
                ),
                "primary_direction": selected_setup.direction if selected_setup is not None else 0,
                "supporting_idea_timeframes": supporting,
                "price": self.position.entry_price,
                "bar": self.step_idx if decision_bar_idx is None else decision_bar_idx,
                "signal_bar": signal_bar,
                "signal_time": signal_time,
                "order_submission_bar": signal_bar,
                "fill_bar": self.step_idx if fill_bar_idx is None else fill_bar_idx,
                "fill_phase": execution_meta.get("fill_quote_source", "bar_open"),
                "fill_quote_source": execution_meta.get("fill_quote_source", "bar_open"),
                "entry_mode": str(getattr(self.strategy, "entry_mode", "legacy")),
                "time": fill_time,
                "decision_time": signal_time,
                "decision_bar_time": bar_time,
                "order_submission_time": (
                    signal_time if order_submission_time is None else order_submission_time
                ),
                "fill_time": fill_time,
                "lots": self.position.size,
                "sl_price": sl_price,
                "tp_price": tp_price,
                **_previous_session_audit(self.strategy, feat_row, float(bar.close)),
                "executed_target_prices": [
                    float(price)
                    for price in (
                        self.position.tp1_price,
                        self.position.tp2_price,
                        self.position.tp3_price,
                    )
                    if price is not None
                ]
                or ([float(tp_price)] if tp_price is not None else []),
                "tp_anchor_ref_price": self.position.entry_tp_ref_price,
                "risk_frac": risk_frac,
                "rr_ratio": self.position.rr_ratio,
                "planned_rr": (
                    float("nan")
                    if self.position.planned_rr is None
                    else float(self.position.planned_rr)
                ),
                "sl_ref": self.position.sl_ref,
                "tp_ref": self.position.tp_ref,
                "sl_buffer": self.position.sl_buffer,
                "exit_mode": self.position.exit_mode,
                "manipulation": self.position.manipulation,
                "n_sl": self.position.n_sl,
                "n_tp": self.position.n_tp,
                "sl_menu": ([] if placed is None else [list(pair) for pair in placed.sl_menu]),
                "sl_candidate_audit": (
                    []
                    if placed is None
                    else [dict(candidate) for candidate in placed.sl_candidate_audit]
                ),
                "tp_menu": ([] if placed is None else [list(pair) for pair in placed.tp_menu]),
                **(
                    self._decision_fields(
                        placed,
                        entry_price=entry_price,
                        risk_frac=risk_frac,
                        entry_equity=entry_equity,
                        feat_row=feat_row,
                        bar_time=bar_time,
                    )
                    if placed is not None
                    else {}
                ),
                "equity": self.account.equity,
                **execution_meta,
                **(
                    {
                        "entry_setup_types": list(entry_candidate.setup_types),
                        "entry_origin_bar": entry_candidate.origin_bar,
                        "entry_origin_time": (
                            self.bars.index[entry_candidate.origin_bar]
                            if self.bars is not None
                            and 0 <= entry_candidate.origin_bar < len(self.bars)
                            else None
                        ),
                        "entry_setup_levels": dict(entry_candidate.setup_levels_snapshot),
                        "entry_state": "ARMED",
                    }
                    if entry_candidate is not None
                    else {}
                ),
                # Recorded on the strategy and baseline paths alike, so the logged
                # risk cannot disagree with the filled lots.
                "stop_distance": (
                    abs(float(self.position.entry_price) - float(sl_price))
                    if sl_price is not None
                    else float("nan")
                ),
                "risk_cash": self._actual_risk_usd(
                    abs(float(self.position.entry_price) - float(sl_price))
                    if sl_price is not None
                    else float("nan")
                ),
                "level_type": entry_level,
                "sweep_delay_s": sweep_delay,
                "action_tp_mode": getattr(self, "_selected_tp_mode", "rr"),
                "asian_high": float(feat_row.get("asian_high", float("nan"))),
                "asian_low": float(feat_row.get("asian_low", float("nan"))),
                "sweep_high": float(feat_row.get("sweep_high", float("nan"))),
                "sweep_low": float(feat_row.get("sweep_low", float("nan"))),
                "manipulation_high": float(feat_row.get("po3_manipulation_high", float("nan"))),
                "manipulation_low": float(feat_row.get("po3_manipulation_low", float("nan"))),
                "manipulation_end": float(feat_row.get("po3_manipulation_end", float("nan"))),
                "distribution_phase": float(feat_row.get("po3_distribution", float("nan"))),
                "entry_rejection_reason": "",
                "ifvg_zone_low": float(
                    feat_row.get(
                        "ifvg_bull_low",
                        feat_row.get("ifvg_bear_low", float("nan")),
                    )
                ),
                "ifvg_zone_high": float(
                    feat_row.get(
                        "ifvg_bull_high",
                        feat_row.get("ifvg_bear_high", float("nan")),
                    )
                ),
            }
        )
        self.sessions_with_trades.add(session_id)
