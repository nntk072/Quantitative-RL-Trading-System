"""Focused simulation execution service."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from trading.execution import (
    TRADE_CASHFLOW_SCHEMA_VERSION,
    Position,
    undo_adverse_quote_level_slippage,
)

from ..mixin_base import RuntimeMixinBase


class TradeAccountingRuntimeMixin(RuntimeMixinBase):
    """Update realized-close bookkeeping and stamp exit risk outcomes."""

    _pending_fill_cost_provenance: dict[str, Any] | None
    _last_realized_close_pnl: float | None
    _last_realized_close_r: float | None
    _pending_realized_r: float | None
    _pending_futures_closed_position: Position | None

    def _note_close(self, pnl: float, realized_r: float | None = None) -> None:
        """Record the realized close PnL/R and start the post-close entry cooldown.

        Only the first close of a step sets the stored values, so several TP legs executing in one
        step keep the aggregate already accumulated by :meth:`_stamp_exit`. The cooldown applies
        only to strategy actions with ``entry_cooldown_bars > 0``.

        Args:
            pnl: Realized close PnL in account currency.
            realized_r: Realized R multiple; defaults to the pending value, if any.
        """
        # The exit fill has already been counted by _stamp_exit. Retain the
        # aggregate when several TP legs execute inside the same env.step().
        if self._last_realized_close_pnl is None:
            self._last_realized_close_pnl = float(pnl)
        if realized_r is None:
            realized_r = self._pending_realized_r
        if self._last_realized_close_r is None and realized_r is not None:
            self._last_realized_close_r = float(realized_r)
        self._pending_realized_r = None
        if self.entry_rules_active and self.entry_cooldown_bars > 0:
            self._cooldown_until_bar = self.step_idx + self.entry_cooldown_bars

    def _stamp_exit(self, record: dict[str, Any], fill_price: float) -> None:
        """Stamp one close fill with identity and cashflow fields and accumulate its PnL/R once.

        Does nothing when no position is open or ``record`` already has a ``fill_id``. Mutates
        ``record`` and the open position. Merges pending fill-cost provenance and the active
        step's execution metadata, derives the closed size from the entry quantity and earlier
        fills, and writes gross price PnL, exit commission, net PnL and realized R (net PnL over
        planned risk). When the position is fully closed it also writes position-level net PnL and
        R, and copies them onto the matching ``open`` row of the trade log.

        Args:
            record: Close-event row, updated in place.
            fill_price: Executed exit price in index points.
        """
        pos = self.position
        if pos is None:
            pos = getattr(self, "_pending_futures_closed_position", None)
        if pos is None or "fill_id" in record:
            return
        cost_provenance = getattr(self, "_pending_fill_cost_provenance", None)
        if isinstance(cost_provenance, dict):
            if record.get("type") in {"stop_close", "tp_close", "tp_partial_close"} and (
                record.get("fill_quote_source") == "bar_range_level"
                or record.get("time_precision") == "bar_interval"
            ):
                slippage = float(self.cost_model.slippage_points)
                raw_bid, raw_ask = undo_adverse_quote_level_slippage(
                    (
                        float(cost_provenance["broker_execution_quote_bid"]),
                        float(cost_provenance["broker_execution_quote_ask"]),
                    ),
                    int(pos.direction),
                    slippage,
                    opening=False,
                )
                cost_provenance.update(
                    {
                        "pre_execution_quote_bid": raw_bid,
                        "pre_execution_quote_ask": raw_ask,
                        "slippage_points_applied_here": slippage,
                        "slippage_applied_here": slippage > 0.0,
                        "slippage_application_mode": (
                            "quote_level_shift" if slippage > 0.0 else "none"
                        ),
                    }
                )
            record.update(cost_provenance)
            self._pending_fill_cost_provenance = None
        active_execution = getattr(self, "_active_step_execution", None)
        if active_execution is not None:
            for key, value in active_execution["metadata"].items():
                record.setdefault(key, value)
        # The environment uses observed ticks only for triggered stop/target
        # exits. Other fills use the bar open, bar close, or an OHLC-derived
        # level. Preserve that distinction in every raw fill record so reports
        # can audit execution-source parity by chronological split.
        record.setdefault(
            "fill_quote_source",
            "bar_range_level" if record.get("time_precision") == "bar_interval" else "bar_close",
        )
        record.setdefault(
            "order_submission_time",
            record.get("decision_time", pos.entry_timestamp),
        )
        if record.get("time_precision") == "bar_interval":
            record.setdefault("fill_time", None)
        else:
            record.setdefault("fill_time", record.get("time"))
        # close_position has already reduced pos.size. Derive each fill's size
        # from immutable entry quantity and previously stamped exit quantities.
        initial = float(pos.initial_size or pos.tp_initial_size or pos.size)
        close_size = max(0.0, initial - float(pos.filled_size) - float(pos.size))
        if close_size <= 1e-9 and "size" in record:
            close_size = float(record["size"])
        pos.filled_size += close_size
        pos.fill_count += 1
        record["position_id"] = pos.position_id
        if pos.origin_decision_id:
            record["origin_decision_id"] = pos.origin_decision_id
        record["fill_id"] = f"{pos.position_id}:f{pos.fill_count}"
        record["size"] = close_size
        record["position_complete"] = bool(pos.size <= 1e-9)
        # Broker pnl already includes exit commission. Entry commission was
        # debited on open; allocate it exactly once, pro rata across fills.
        is_futures = getattr(self.broker, "asset_class", "non_futures") == "futures"
        if is_futures:
            entry_fee_cents = int(pos.futures_entry_fee_cents_last_fill)
            exit_fee_cents = int(pos.futures_exit_fee_cents_last_fill)
            entry_cost = entry_fee_cents / 100.0
            exit_commission = exit_fee_cents / 100.0
            profile = self.broker.futures_execution_profile
            if profile is None:
                raise ValueError("futures trade accounting requires its execution profile")
            entry_cents_per_contract = profile.policy.round_trip_fee_per_contract_cents // 2
            exit_cents_per_contract = (
                profile.policy.round_trip_fee_per_contract_cents - entry_cents_per_contract
            )
            contracts_per_lot = Fraction(
                profile.mapping.contracts_per_lot_num,
                profile.mapping.contracts_per_lot_den,
            )
            entry_commission_per_lot = float(
                Fraction(entry_cents_per_contract, 100) * contracts_per_lot
            )
            commission_per_lot = float(Fraction(exit_cents_per_contract, 100) * contracts_per_lot)
            record["futures_entry_fee_allocated_cents"] = entry_fee_cents
            record["futures_exit_fee_cents"] = exit_fee_cents
            record["futures_round_trip_fee_cents_per_contract"] = (
                pos.futures_round_trip_fee_cents_per_contract
            )
            record["futures_round_trip_fee_cents_total"] = (
                pos.futures_entry_fee_cents_total + pos.futures_exit_fee_cents_total
            )
            for row in reversed(self.trade_log):
                if row.get("type") == "open" and row.get("position_id") == pos.position_id:
                    row["entry_commission"] = pos.futures_entry_fee_cents_total / 100.0
                    row["commission_per_lot"] = entry_commission_per_lot
                    row["futures_round_trip_fee_cents_per_contract"] = (
                        pos.futures_round_trip_fee_cents_per_contract
                    )
                    row["futures_round_trip_fee_cents_total"] = (
                        pos.futures_entry_fee_cents_total + pos.futures_exit_fee_cents_total
                    )
                    row["futures_entry_fee_cents"] = pos.futures_entry_fee_cents_total
                    row["futures_exit_fee_cents"] = pos.futures_exit_fee_cents_total
                    break
        else:
            entry_cost = float(self.broker.cost_model.total_cost(close_size))
            exit_commission = float(self.broker.cost_model.total_cost(close_size))
            commission_per_lot = float(self.broker.cost_model.commission_per_lot)
        contract_size = float(self.broker.contract_size)
        point_value = float(self.broker.cost_model.point_value)
        entry_price = float(pos.entry_price)
        if is_futures:
            profile = self.broker.futures_execution_profile
            if (
                profile is None
                or pos.futures_contracts_last_fill <= 0
                or not pos.futures_closed_entry_fill_ticks_last
                or not pos.futures_exit_fill_ticks_last
            ):
                raise ValueError("futures close record requires its exact contract fill")
            gross_price_pnl = pos.futures_gross_pnl_cents_last / 100.0
            closed_contracts = pos.futures_contracts_last_fill
            entry_ticks = Fraction(
                sum(
                    price_ticks * contracts
                    for price_ticks, contracts in pos.futures_closed_entry_fill_ticks_last
                ),
                closed_contracts,
            )
            entry_price = float(entry_ticks * profile.instrument.tick_size)
            record["futures_contracts_closed"] = pos.futures_contracts_last_fill
            record["futures_entry_fill_levels"] = pos.futures_closed_entry_fill_ticks_last
            record["futures_exit_fill_levels"] = pos.futures_exit_fill_ticks_last
        else:
            gross_price_pnl = (
                (float(fill_price) - float(pos.entry_price))
                * int(pos.direction)
                * close_size
                * contract_size
                * point_value
            )
        record.update(
            {
                "cashflow_schema_version": TRADE_CASHFLOW_SCHEMA_VERSION,
                "direction": int(pos.direction),
                "entry_price": entry_price,
                "contract_size": contract_size,
                "point_value": point_value,
                "commission_per_lot": commission_per_lot,
                "gross_price_pnl": gross_price_pnl,
                "exit_commission": exit_commission,
            }
        )
        net_pnl = float(record.get("pnl", 0.0)) - entry_cost
        record["entry_commission_allocated"] = entry_cost
        record["net_pnl"] = net_pnl
        pos.position_net_pnl += net_pnl
        risk_usd = pos.planned_risk_usd
        if risk_usd is None or risk_usd <= 1e-12:
            dist = float(pos.stop_distance)
            if dist <= 1e-12 and pos.sl_initial_price is not None:
                dist = abs(float(pos.entry_price) - float(pos.sl_initial_price))
            risk_usd = (
                dist * initial * float(getattr(self.broker, "contract_size", 1.0)) * point_value
            )
        realized = net_pnl / risk_usd if risk_usd > 1e-12 else float("nan")
        planned = pos.planned_rr
        record["sl_ref"] = pos.sl_ref
        record["tp_ref"] = pos.tp_ref
        record["planned_rr"] = float("nan") if planned is None else float(planned)
        record["realized_r"] = realized
        previous_pnl = self._last_realized_close_pnl
        self._last_realized_close_pnl = (0.0 if previous_pnl is None else previous_pnl) + net_pnl
        if np.isfinite(realized):
            previous_r = self._last_realized_close_r
            self._last_realized_close_r = (0.0 if previous_r is None else previous_r) + realized
            self._pending_realized_r = self._last_realized_close_r
        record["exit_mode"] = pos.exit_mode
        record["sl_buffer"] = pos.sl_buffer
        record["manipulation"] = pos.manipulation
        record["n_sl"] = pos.n_sl
        record["n_tp"] = pos.n_tp
        if record["position_complete"]:
            record["position_net_pnl"] = pos.position_net_pnl
            record["position_realized_r"] = (
                pos.position_net_pnl / risk_usd if risk_usd > 1e-12 else float("nan")
            )
            for row in reversed(self.trade_log):
                if row.get("type") == "open" and row.get("position_id") == pos.position_id:
                    row["realized_r"] = record["position_realized_r"]
                    row["position_net_pnl"] = pos.position_net_pnl
                    row["position_complete"] = True
                    break
            if getattr(self, "_pending_futures_closed_position", None) is pos:
                self._pending_futures_closed_position = None
        if is_futures:
            close_time_ns = _verified_tick_close_time_ns(record)
            transition = getattr(self, "_futures_simulator_account_transition", None)
            if close_time_ns is not None and transition is not None:
                transition.record_verified_close_time(close_time_ns)


def _verified_tick_close_time_ns(record: dict[str, Any]) -> int | None:
    """Return only explicitly recorded, timezone-aware tick close timestamps.

    Args:
        record: Closed-trade record containing tick-source and fill-time fields.

    Returns:
        UTC nanoseconds for a valid tick fill timestamp, or ``None`` otherwise.
    """
    if record.get("fill_quote_source") != "tick":
        return None
    value = record.get("actual_tick_time")
    if value is None:
        value = record.get("fill_time")
    if value is None:
        return None
    if type(value) is int:
        return value if value >= 0 else None
    try:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None or pd.isna(timestamp):
            return None
        return int(timestamp.tz_convert("UTC").value)
    except Exception:
        # A malformed source timestamp must never fail after the broker has
        # already committed the close. Missing verified time stays fail-closed.
        return None
