from __future__ import annotations

from typing import Any

import pandas as pd

from market_data.loading.ticks import TickExecutionUnavailable
from simulation.entry_state import EntryCandidate
from trading.execution import (
    FILL_COST_PROVENANCE_SCHEMA_VERSION,
    Position,
    adverse_points_vs_reference,
)

from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase
from ..positions.entry_record import TradeEntryRecordRuntimeMixin
from ..positions.opening import PositionOpenRuntimeMixin
from .orders import EntryOrderRuntimeMixin


class EntryExecutionRuntimeMixin(
    EntryOrderRuntimeMixin,
    PositionOpenRuntimeMixin,
    TradeEntryRecordRuntimeMixin,
    RuntimeMixinBase,
):
    """Resolve entry quotes, opposing positions, and accepted position opens."""

    position: Position | None
    _opened_this_step: bool
    _position_sequence: int

    def _resolve_entry_execution_quote(
        self,
        fill_bid: float,
        fill_ask: float,
        fill_time: Any,
        order_submission_time: Any | None,
    ) -> tuple[float, float, Any, dict[str, Any]]:
        """Resolve the executable quote and timing metadata for an entry.

        Uses the step's active execution quote when present. Otherwise, when tick execution is
        required or randomized latency is positive, it samples a tick quote at the order time. With
        neither, the supplied bar quote and time are returned unchanged with empty metadata.

        Args:
            fill_bid: Bar-derived bid used when no tick quote applies.
            fill_ask: Bar-derived ask used when no tick quote applies.
            fill_time: Bar-derived fill time.
            order_submission_time: Time the order became active; ``None`` falls back to ``fill_time``.

        Returns:
            ``(bid, ask, fill_time, execution_meta)``.
        """
        execution_meta: dict[str, Any] = {}
        active_execution = getattr(self, "_active_step_execution", None)
        if active_execution is not None:
            execution_quote = active_execution["quote"]
            execution_meta = dict(active_execution["metadata"])
            execution_order_time = execution_quote.order_time
            fill_bid, fill_ask = execution_quote.bid, execution_quote.ask
            fill_time = execution_quote.tick_time
            execution_meta["execution_order_time"] = execution_order_time
        elif (
            getattr(self, "tick_execution_required", False)
            or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
        ):
            execution_order_time = (
                pd.Timestamp(fill_time)
                if self.fill_latency_bars > 0
                else pd.Timestamp(
                    fill_time if order_submission_time is None else order_submission_time
                )
            )
            event_key = (
                f"bar_fill:{execution_order_time.value}"
                if getattr(self, "randomized_fill_latency_ms", 0.0) > 0
                else None
            )
            execution_quote, execution_meta = self._resolve_randomized_tick_quote(
                execution_order_time,
                event_key=event_key,
            )
            fill_bid, fill_ask = execution_quote.bid, execution_quote.ask
            fill_time = execution_quote.tick_time
            execution_meta["execution_order_time"] = execution_order_time
        return fill_bid, fill_ask, fill_time, execution_meta

    def _close_opposing_position(
        self,
        discrete_action: int,
        fill_bid: float,
        fill_ask: float,
        fill_time: Any,
        bar_time: Any,
        order_submission_time: Any | None,
        session_id: int,
        execution_meta: dict[str, Any],
    ) -> None:
        """Close an open position whose direction differs from the new entry.

        Mutates the environment: books the close at ``(fill_bid, fill_ask)``, appends a ``close`` row
        to the trade log, clears the position, adds the session to ``sessions_with_trades`` and
        records the close PnL. Does nothing when there is no opposing position.

        Args:
            discrete_action: Direction of the incoming entry.
            fill_bid: Bid used to close.
            fill_ask: Ask used to close.
            fill_time: Time of the close fill.
            bar_time: Start time of the decision bar.
            order_submission_time: Time the order became active; ``None`` derives the decision time
                from the bar time.
            session_id: Session id credited with the trade.
            execution_meta: Execution metadata merged into the close row.
        """
        if self.position is not None and self.position.direction != discrete_action:
            pnl, fill_price = self._close_at_quote(
                self.position,
                (fill_bid, fill_ask),
                tick_fill=True,
            )
            record = {
                "type": "close",
                "pnl": pnl,
                "price": fill_price,
                "fill_quote_source": execution_meta.get("fill_quote_source", "bar_open"),
                "bar": self.step_idx,
                "time": fill_time,
                "decision_time": (
                    pd.Timestamp(order_submission_time)
                    if order_submission_time is not None
                    else pd.Timestamp(bar_time) + pd.Timedelta(minutes=self._minutes_per_step)
                ),
                "decision_bar_time": bar_time,
                "order_submission_time": (
                    bar_time if order_submission_time is None else order_submission_time
                ),
                "fill_time": fill_time,
                "equity": self.account.equity,
                **execution_meta,
            }
            self._stamp_exit(record, fill_price)
            self.trade_log.append(record)
            self.position = None
            self.sessions_with_trades.add(session_id)
            self._note_close(pnl)

    def _open_entry_position(
        self,
        discrete_action: int,
        fill_bid: float,
        fill_ask: float,
        lots: float,
        sl_price: float | None,
    ) -> tuple[float, bool]:
        """Open the position unless the stop is already hit at the fill quote.

        A long is refused when ``fill_bid <= sl_price`` and a short when ``fill_ask >= sl_price``
        (inclusive), recorded as ``sl_already_hit``; a broker refusal is recorded as
        ``insufficient_margin``. On success the position is marked to market at the fill quote.

        Args:
            discrete_action: Entry direction, ``1`` long or ``-1`` short.
            fill_bid: Bid at the fill.
            fill_ask: Ask at the fill.
            lots: Position size in lots.
            sl_price: Stop price, or ``None`` for no stop check.

        Returns:
            ``(entry_equity, opened)`` with the equity before the open and whether a position now exists.
        """
        entry_equity = float(self.account.equity)
        sl_already_hit = False
        if sl_price is not None and (
            discrete_action == 1
            and fill_bid <= sl_price
            or discrete_action == -1
            and fill_ask >= sl_price
        ):
            sl_already_hit = True
        if not sl_already_hit:
            self.position = self._open_at_quote(
                (fill_bid, fill_ask),
                lots,
                discrete_action,
                # Entry quote stress is applied before geometry and sizing in
                # _try_enter_position; applying it again here would double it.
                tick_fill=False,
            )
            if self.position is None:
                self._reject("insufficient_margin")
            else:
                self.broker.mark_to_market(self.account, self.position, (fill_bid, fill_ask))
        else:
            self.position = None
            self._reject("sl_already_hit")
        return entry_equity, self.position is not None

    def _try_enter_position(
        self,
        discrete_action: int,
        risk_frac: float,
        rr_ratio: float,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        session_id: int,
        fill_bid: float,
        fill_ask: float,
        fill_time: Any,
        entry_candidate: EntryCandidate | None = None,
        fill_bar_idx: int | None = None,
        order_submission_time: Any | None = None,
        decision_bar_idx: int | None = None,
        signal_bar_idx: int | None = None,
        order_id: str | None = None,
    ) -> None:
        """Attempt a flip or new entry through explicit execution stages.

        Stages: resolve the entry quote (a tick-wait failure refuses the entry as
        ``no_executable_tick_within_wait``), close any opposing position, apply market-entry
        slippage and the tick entry-cost cap (``entry_cost_above_cap``), build stop and target
        levels and size, check risk capacity, open the position, initialize it, and append the
        ``open`` trade row. Returns silently at any stage that refuses the entry.

        Args:
            discrete_action: Entry direction, ``1`` long or ``-1`` short.
            risk_frac: Decoded risk fraction.
            rr_ratio: Decoded reward-to-risk ratio or target fraction.
            bar: Current market bar; its open is the slippage reference.
            feat_row: Feature values for the decision bar.
            bar_time: Start time of the decision bar.
            session_id: Session id of the decision bar.
            fill_bid: Bar-derived bid at the fill.
            fill_ask: Bar-derived ask at the fill.
            fill_time: Bar-derived fill time.
            entry_candidate: Entry state machine candidate, if any.
            fill_bar_idx: Bar index of the fill.
            order_submission_time: Time the order became active.
            decision_bar_idx: Bar index of the decision.
            signal_bar_idx: Bar index of the signal.
            order_id: Pending order identity, when the entry came from a resting order.

        Raises:
            TickExecutionUnavailable: Re-raised when no executable tick is found and no tick book
                is configured.
        """
        if (
            self.position is not None
            and self.position.direction != discrete_action
            and (
                getattr(self, "tick_execution_required", False)
                or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
            )
        ):
            exit_order_time = (
                pd.Timestamp(fill_time)
                if self.fill_latency_bars > 0 or order_submission_time is None
                else pd.Timestamp(order_submission_time)
            )
            exit_quote, exit_meta = self._resolve_randomized_tick_quote(
                exit_order_time,
                uncapped_wait=True,
            )
            self._close_opposing_position(
                discrete_action,
                exit_quote.bid,
                exit_quote.ask,
                exit_quote.tick_time,
                bar_time,
                order_submission_time,
                session_id,
                exit_meta,
            )
            order_submission_time = pd.Timestamp(exit_quote.tick_time) + pd.Timedelta(1, unit="ns")
            fill_time = order_submission_time
        try:
            fill_bid, fill_ask, fill_time, execution_meta = self._resolve_entry_execution_quote(
                fill_bid, fill_ask, fill_time, order_submission_time
            )
        except TickExecutionUnavailable:
            # No tick within the wait cap of the order: refuse the entry rather than end the run.
            # A missing TickBook is a configuration error and still raises.
            if self._tickbook is None:
                raise
            self._reject("no_executable_tick_within_wait")
            return
        self._close_opposing_position(
            discrete_action,
            fill_bid,
            fill_ask,
            fill_time,
            bar_time,
            order_submission_time,
            session_id,
            execution_meta,
        )
        if self.position is not None or discrete_action not in (1, -1):
            return
        # Size and place protection from the quote that will actually open a
        # market position. Resting limits retain their hard price bound and do
        # not receive adverse market slippage.
        market_fill = execution_meta.get("order_type") != "limit"
        pre_execution_quote = (float(fill_bid), float(fill_ask))
        entry_slippage = 0.0
        if market_fill:
            open_reference = float(bar.open)
            if self._tickbook is not None and self.tick_fill_slippage_points > 0.0:
                # Entry cost = spread (longs buy the ask) + adverse move from the bar open.
                # Above the cap the trade is not opened: refuse before any level is placed.
                spread_in = (fill_ask - fill_bid) if discrete_action == 1 else 0.0
                adverse_in = adverse_points_vs_reference(
                    (fill_bid, fill_ask), discrete_action, open_reference, opening=True
                )
                if spread_in + adverse_in > self.tick_fill_slippage_points:
                    self._reject("entry_cost_above_cap")
                    return
            fill_bid, fill_ask = self._adverse_tick_fill_quote(
                (fill_bid, fill_ask), discrete_action, opening=True, reference=open_reference
            )
            entry_slippage = float(self._last_fill_slippage)
            if entry_slippage > 0.0:
                execution_meta["entry_slippage_applied"] = True
                execution_meta["entry_slippage_points"] = entry_slippage
        execution_meta.update(
            {
                "fill_cost_provenance_schema_version": FILL_COST_PROVENANCE_SCHEMA_VERSION,
                "pre_execution_quote_bid": pre_execution_quote[0],
                "pre_execution_quote_ask": pre_execution_quote[1],
                "broker_execution_quote_bid": float(fill_bid),
                "broker_execution_quote_ask": float(fill_ask),
                "slippage_points_applied_here": entry_slippage if market_fill else 0.0,
                "slippage_applied_here": bool(market_fill and entry_slippage > 0.0),
                "slippage_application_mode": (
                    "transacted_side" if market_fill and entry_slippage > 0.0 else "none"
                ),
            }
        )
        entry_price, sl_price, tp_price, lots, has_levels, placed = self._build_entry_levels(
            discrete_action,
            risk_frac,
            rr_ratio,
            feat_row,
            fill_bid,
            fill_ask,
            entry_reference_price=(
                float(execution_meta["limit_price"])
                if execution_meta.get("order_type") == "limit"
                else None
            ),
        )
        if not has_levels:
            return
        if not self._entry_risk_capacity_allows(entry_price, sl_price, lots, has_levels):
            return
        entry_equity, opened = self._open_entry_position(
            discrete_action, fill_bid, fill_ask, lots, sl_price
        )
        if not opened:
            return
        entry_level, sweep_delay, signal_bar, signal_time = self._initialize_open_position(
            discrete_action,
            risk_frac,
            rr_ratio,
            entry_price,
            sl_price,
            tp_price,
            placed,
            feat_row,
            fill_time,
            session_id,
            entry_candidate,
            bar_time,
            signal_bar_idx,
        )
        self._append_open_trade(
            discrete_action=discrete_action,
            risk_frac=risk_frac,
            bar=bar,
            feat_row=feat_row,
            bar_time=bar_time,
            session_id=session_id,
            fill_time=fill_time,
            sl_price=sl_price,
            tp_price=tp_price,
            placed=placed,
            entry_price=entry_price,
            entry_equity=entry_equity,
            execution_meta=execution_meta,
            entry_candidate=entry_candidate,
            fill_bar_idx=fill_bar_idx,
            order_submission_time=order_submission_time,
            decision_bar_idx=decision_bar_idx,
            signal_bar=signal_bar,
            signal_time=signal_time,
            entry_level=entry_level,
            sweep_delay=sweep_delay,
            order_id=order_id,
        )
