from __future__ import annotations

from copy import copy
from typing import Any, cast

import numpy as np
import pandas as pd

from trading.execution import Position, raw_spread_to_price
from trading.policy import uses_fixed_risk_budget
from trading.risk import (
    RISK_BREACH_EVENT_SCHEMA_V2,
    adverse_position_loss_limit_usd,
    approve_dynamic_risk,
    compute_lots_with_execution_reserve,
    guardrail_breach_scope,
    modeled_execution_reserve_usd,
    risk_budget_from_equity,
    stop_loss_risk_usd,
)

from ..mixin_base import RuntimeMixinBase


class RiskRuntimeMixin(RuntimeMixinBase):
    """Apply account guardrails and calculate entry risk budgets and size."""

    position: Position | None
    _year_failed: bool
    cycle_failures: int
    _peak_eod_dd_locked: bool

    def _check_guardrails(
        self,
        bar_time: Any,
        session_id: int,
        fill_bid: float,
        fill_ask: float,
        fill_time: Any | None = None,
        bar: Any | None = None,
    ) -> tuple[str | None, bool, bool, bool]:
        """Check account guardrail breaches and apply forced closes.

        When a position that was open for the whole bar is held, the account is valued at both the
        favorable and adverse extremes of the bar (a favorable wick can raise trailing equity before
        the adverse wick breaches a hard floor). A breach force-closes any open position, records it
        in ``breach_log`` and ``breach_events`` and, for repeated payouts, logs a cycle failure.
        Rollout-scoped breaches latch ``_year_failed``; session-scoped breaches block the session.
        Mutates the position, account, trade log and breach state.

        Args:
            bar_time: Start time of the bar.
            session_id: Session id of the bar.
            fill_bid: Bid used for the forced close.
            fill_ask: Ask used for the forced close.
            fill_time: Time of the fill quote; defaults to ``bar_time``.
            bar: Completed candle used to evaluate intrabar hard-risk breaches.

        Returns:
            ``(reason, session_blocked, done, truncated)``. ``reason`` is the breach reason or
            ``None``. ``session_blocked`` is ``True`` once a prior session or rollout failure blocks
            new entries. ``done`` is ``True`` on a breach for episodic, repeated-payout and survival
            runs; non-episodic evaluation continues with the failed account blocked. ``truncated``
            is always ``False``.
        """
        risk_account = self.account
        position_entry = (
            None
            if self.position is None or self.position.entry_timestamp is None
            else pd.Timestamp(cast(Any, self.position.entry_timestamp))
        )
        full_bar_open_position = position_entry is None or position_entry <= pd.Timestamp(bar_time)
        if self.position is not None and bar is not None and full_bar_open_position:
            # Use both OHLC extremes: a favorable wick can raise trailing equity
            # before the adverse wick breaches a hard account floor.
            risk_account = copy(self.account)
            risk_position = copy(self.position)
            spread = raw_spread_to_price(float(bar.spread), self.cost_model.point_size)
            favorable_price = float(bar.high if risk_position.direction == 1 else bar.low)
            adverse_price = float(bar.low if risk_position.direction == 1 else bar.high)
            for price in (favorable_price, adverse_price):
                quote = self.cost_model.bar_quote(price, bar_spread=spread)
                self.broker.mark_to_market(risk_account, risk_position, quote)

        if self.repeated_payout_policy or self.episodic:
            reason = self.guardrails.breach_reason(risk_account)
            session_blocked = False
        elif self._year_failed:
            session_blocked = True
            reason = None
        else:
            session_blocked = session_id in self.breached_sessions
            reason = None if session_blocked else self.guardrails.breach_reason(risk_account)
            if reason:
                self.breached_sessions.add(session_id)
                session_blocked = True

        if reason:
            if guardrail_breach_scope(reason) == "rollout":
                self._year_failed = True
            breach_equity = float(risk_account.equity)
            # Capture the same selected basis used by the decision, before any
            # forced-close cashflow changes the account state.
            breach_daily_loss = float(risk_account.canonical_daily_loss())
            breach_daily_pnl_basis = self.account.daily_pnl_basis
            # Preserve the precise valuation boundary separately from the
            # decision-bar label. The prefix lets replay distinguish a fill
            # that caused this breach from an entry recorded afterward.
            detection_time = pd.Timestamp(fill_time if fill_time is not None else bar_time)
            breach_event_prefix = len(self.trade_log)
            if self.position is not None:
                execution_meta: dict[str, Any] = {}
                if (
                    getattr(self, "tick_execution_required", False)
                    or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
                ):
                    active_execution = getattr(self, "_active_step_execution", None)
                    if active_execution is not None:
                        # The current step already resolved the executable tick
                        # used to value the position and detect this breach.
                        # Reuse that quote, as the event backtest does through
                        # its per-bar execution cache, instead of sampling a
                        # second latency and pushing liquidation forward again.
                        quote = active_execution["quote"]
                        execution_meta = dict(active_execution["metadata"])
                    else:
                        quote, execution_meta = self._resolve_randomized_tick_quote(
                            pd.Timestamp(fill_time if fill_time is not None else bar_time),
                            uncapped_wait=True,
                        )
                    fill_bid, fill_ask = quote.bid, quote.ask
                    fill_time = quote.tick_time
                pnl, fill_price = self._close_at_quote(
                    self.position,
                    (fill_bid, fill_ask),
                    tick_fill=True,
                )
                record = {
                    "type": "forced_close",
                    "pnl": pnl,
                    "price": fill_price,
                    "reason": reason,
                    "bar": self.step_idx,
                    "time": bar_time,
                    "decision_time": bar_time,
                    "fill_time": fill_time if fill_time is not None else bar_time,
                    "equity": self.account.equity,
                    "daily_loss": self.account.daily_loss,
                    **execution_meta,
                }
                self._stamp_exit(record, fill_price)
                self.trade_log.append(record)
                self.position = None
                self.sessions_with_trades.add(session_id)
                self._note_close(pnl)
            self.breach_log.append(reason)
            self.breach_events.append(
                {
                    "schema_version": RISK_BREACH_EVENT_SCHEMA_V2,
                    "time": pd.Timestamp(bar_time) + pd.Timedelta(minutes=self._minutes_per_step),
                    "detection_time": detection_time,
                    "trade_event_count": breach_event_prefix,
                    "session_id": session_id,
                    "reason": reason,
                    "equity": breach_equity,
                    "daily_loss": breach_daily_loss,
                    "daily_pnl_basis": breach_daily_pnl_basis,
                    "fill_time": fill_time if fill_time is not None else bar_time,
                }
            )
            if self.repeated_payout_policy:
                self.cycle_failures += 1
                self.cycle_events.append(
                    {
                        "type": "cycle_failure",
                        "time": self.breach_events[-1]["time"],
                        "cycle": int(self.cycle_count),
                        "outcome": "failure",
                        "reason": reason,
                        "equity": float(self.account.equity),
                        "cumulative_payouts": float(self.cumulative_payouts),
                        "total_economic_value": float(
                            self.account.equity + self.cumulative_payouts
                        ),
                    }
                )
            # Repeated-payout breaches fail the sustainability path during
            # chronological evaluation. Non-episodic evaluation also latches
            # the account failure across later sessions while allowing the
            # split rollout to finish its configured horizon.
            # Survival qualification treats the first hard breach as a terminal
            # infeasible path, even though ordinary full-split evaluation keeps
            # walking the calendar to report post-breach behavior.
            done = self.episodic or self.repeated_payout_policy or self.reward_mode == "survival"
            truncated = False
        elif session_blocked:
            done = False
            truncated = False
        else:
            done = False
            truncated = False

        return reason, session_blocked, done, truncated

    def _apply_peak_trailing_dd(
        self, fill_bid: float, fill_ask: float, bar_time: Any, fill_time: Any | None = None
    ) -> bool:
        """Keep peak trailing drawdown inside the training ceiling.

        This is strategy behavior, not an FTMO kill and not a breakeven stop. At or beyond the
        ceiling (inclusive) the open position is closed at the current quote, or at the first
        executable tick under tick execution. Its stop and target prices are left unchanged. New
        entries are refused while drawdown from the peak is still at the ceiling. Disabled when the
        limit is not positive. Mutates the position and trade log.

        Args:
            fill_bid: Bid used for the close.
            fill_ask: Ask used for the close.
            bar_time: Start time of the bar.
            fill_time: Time of the fill quote.

        Returns:
            ``True`` while the drawdown is at or beyond the ceiling.
        """
        limit = self.peak_trailing_dd_limit
        if limit <= 0.0:
            return False
        if float(self.account.trailing_drawdown_pct()) < limit:
            return False
        self._peak_dd_fired = True
        if self.position is not None:
            execution_meta: dict[str, Any] = {}
            if (
                getattr(self, "tick_execution_required", False)
                or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
            ):
                order_time = (
                    pd.Timestamp(fill_time)
                    if fill_time is not None
                    else pd.Timestamp(bar_time) + pd.Timedelta(minutes=self._minutes_per_step)
                )
                quote, execution_meta = self._resolve_randomized_tick_quote(
                    order_time, uncapped_wait=True
                )
                fill_bid, fill_ask = quote.bid, quote.ask
                fill_time = quote.tick_time
            pnl, fill_price = self._close_at_quote(
                self.position,
                (fill_bid, fill_ask),
                tick_fill=True,
            )
            record = {
                "type": "close",
                "pnl": pnl,
                "price": fill_price,
                "reason": "peak_dd_behavior",
                "bar": self.step_idx,
                "time": bar_time,
                "decision_time": bar_time,
                "fill_time": fill_time if fill_time is not None else bar_time,
                "equity": self.account.equity,
                **execution_meta,
            }
            self._stamp_exit(record, fill_price)
            self.trade_log.append(record)
            self.position = None
            self.sessions_with_trades.add(self._current_session_id())
            self._note_close(pnl)
        return True

    def _apply_peak_eod_trailing_dd(
        self,
        fill_bid: float,
        fill_ask: float,
        bar_time: Any,
        *,
        is_eod: bool,
        fill_time: Any | None = None,
    ) -> bool:
        """Apply a fixed-dollar trailing rule using completed NY-session equity.

        The watermark and diagnostic are updated at every session end. When enabled, a configured
        dollar drawdown (inclusive) closes an open position at that session's quote and blocks entries
        until a later end-of-day equity high is made. Away from a session end the current lock is
        returned unchanged.

        Args:
            fill_bid: Bid used for the close.
            fill_ask: Ask used for the close.
            bar_time: Start time of the bar.
            is_eod: Whether this bar ends the session.
            fill_time: Time of the fill quote.

        Returns:
            Whether entries are blocked by the end-of-day drawdown lock; always ``False`` when the
            rule is disabled.
        """
        limit = self._peak_eod_trailing_dd_limit_usd
        if not is_eod:
            return bool(self._peak_eod_dd_locked)

        drawdown_usd = self.account.peak_eod_drawdown_usd
        if limit > 0.0 and drawdown_usd >= limit:
            self._peak_eod_dd_locked = True
            self._peak_dd_fired = True
            if self.position is not None:
                execution_meta: dict[str, Any] = {}
                if (
                    getattr(self, "tick_execution_required", False)
                    or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
                ):
                    order_time = (
                        pd.Timestamp(fill_time)
                        if fill_time is not None
                        else pd.Timestamp(bar_time) + pd.Timedelta(minutes=self._minutes_per_step)
                    )
                    quote, execution_meta = self._resolve_randomized_tick_quote(
                        order_time, uncapped_wait=True
                    )
                    fill_bid, fill_ask = quote.bid, quote.ask
                    fill_time = quote.tick_time
                pnl, fill_price = self._close_at_quote(
                    self.position,
                    (fill_bid, fill_ask),
                    tick_fill=True,
                )
                record = {
                    "type": "close",
                    "pnl": pnl,
                    "price": fill_price,
                    "reason": "peak_eod_dd_behavior",
                    "bar": self.step_idx,
                    "time": bar_time,
                    "decision_time": bar_time,
                    "fill_time": fill_time if fill_time is not None else bar_time,
                    "equity": self.account.equity,
                    "peak_eod_equity": self.account.peak_eod_equity,
                    "peak_eod_drawdown_usd": self.account.peak_eod_drawdown_usd,
                    **execution_meta,
                }
                self._stamp_exit(record, fill_price)
                self.trade_log.append(record)
                self.position = None
                self.sessions_with_trades.add(self._current_session_id())
                self._note_close(pnl)

        elif limit > 0.0 and float(self.account.equity) > float(self.account.peak_eod_equity):
            self._peak_eod_dd_locked = False

        self.account.record_eod_equity()
        return self._peak_eod_dd_locked if limit > 0.0 else False

    def _sizing_equity(self) -> float:
        """Return the equity basis for lot sizing (dynamic risk mode only).

        In ``risk_mode="dynamic"`` the agent's ``risk_frac`` acts on live account equity, so risk
        per trade drifts with the balance. In ``risk_mode="fixed"`` sizing never touches this value:
        the dollar budget comes from ``fixed_risk_usd`` via :meth:`_risk_budget_usd` and is passed to
        ``compute_lots`` as an explicit amount, which is what makes 1R exactly ``fixed_risk_usd`` at
        every stop width.

        Returns:
            Current account equity.
        """
        return float(self.account.equity)

    def _risk_budget_usd(self, risk_frac: float) -> float:
        """Return the dollar risk requested for the next trade, by sizing mode.

        ``fixed`` (and repeated-payout fixed sizing) gives ``fixed_risk_usd``, independent of equity
        and ``risk_frac``. ``dollar_band`` gives the normalized action coordinate times its dollar
        ceiling. Repeated-payout dynamic sizing is approved against the remaining daily and account
        capacity. Otherwise the budget is live equity times ``risk_frac``. Records the requested,
        approved and reserve amounts on the environment.

        Args:
            risk_frac: Agent-selected risk fraction or band coordinate.

        Returns:
            Dollar risk budget.
        """
        if uses_fixed_risk_budget(
            self.risk_mode, bool(getattr(self, "repeated_payout_policy", False))
        ):
            return float(self.fixed_risk_usd)
        if self.risk_mode == "dollar_band":
            requested = self._risk_band_action_unit(risk_frac) * float(self.risk_band_max_usd)
            self._last_requested_risk_usd = requested
            self._last_approved_risk_usd = requested
            self._last_execution_reserve_usd = 0.0
            return requested
        if bool(getattr(self, "repeated_payout_policy", False)):
            decision = approve_dynamic_risk(
                equity=self.account.equity,
                risk_frac=risk_frac,
                max_agent_risk_frac=self.trading_policy.max_agent_risk_frac,
                daily_capacity=self.account.remaining_daily_capacity(
                    self.guardrails.daily_limit_for(self.account)
                ),
                account_capacity=self.account.remaining_account_capacity(
                    self.guardrails.max_loss_floor_for(self.account)
                ),
                execution_reserve_usd=self.trading_policy.execution_reserve_usd,
            )
            self._last_requested_risk_usd = decision.requested_usd
            self._last_approved_risk_usd = decision.approved_usd
            self._last_execution_reserve_usd = decision.execution_reserve_usd
            return decision.approved_usd
        requested = risk_budget_from_equity(self.account.equity, risk_frac)
        self._last_requested_risk_usd = requested
        if not bool(getattr(self, "repeated_payout_policy", False)):
            self._last_approved_risk_usd = requested
        self._last_execution_reserve_usd = 0.0
        return requested

    def _risk_band_action_unit(self, risk_frac: float) -> float:
        """Normalize the configured risk-action range to the dollar band ``[0, 1]``.

        Args:
            risk_frac: Decoded risk action value inside ``risk_frac_range``.

        Returns:
            Position in the range, clipped to ``[0, 1]``.

        Raises:
            ValueError: If ``risk_frac_range`` is empty.
        """
        low, high = self.risk_frac_range
        if high <= low:
            raise ValueError("dollar-band risk action requires a nonempty risk_frac_range")
        return float(np.clip((float(risk_frac) - low) / (high - low), 0.0, 1.0))

    def _modeled_execution_reserve_usd(self, lots: float) -> float:
        """Return the variable execution loss allowance implied by the active cost model.

        Entry spread is already embedded in the actual bid/ask ``entry_price`` used by stop-risk
        sizing. This reserve therefore covers adverse stop slippage plus explicit commission on
        both entry and exit.

        Args:
            lots: Position size in lots.

        Returns:
            Reserve in account currency.
        """
        return modeled_execution_reserve_usd(
            lots=lots,
            slippage_points=self.cost_model.slippage_points,
            commission_per_lot=self.cost_model.commission_per_lot,
            contract_size=self.contract_size,
            point_value=self.cost_model.point_value,
        )

    def _compute_lots_for(self, risk_frac: float, entry_price: float, sl_price: float) -> float:
        """Return the lot size for one trade under the active sizing mode.

        Every sizing mode honors the resolved per-trade policy and configured ceiling. Dynamic risk
        scales with equity; dollar-band risk is independent of equity and includes the modeled
        reserve within its dollar budget. Records the approved risk and execution reserve on the
        environment.

        Args:
            risk_frac: Agent-selected risk fraction or band coordinate.
            entry_price: Expected entry price.
            sl_price: Stop price.

        Returns:
            Lots after the risk budget, lot bounds and lot step are applied.
        """
        if bool(getattr(self, "repeated_payout_policy", False)):
            approved_total_risk = self._risk_budget_usd(risk_frac)
            if self.guardrails.max_room_risk_frac > 0.0:
                approved_total_risk = min(
                    approved_total_risk, self.guardrails.risk_per_trade_limit_for(self.account)
                )
                self._last_approved_risk_usd = approved_total_risk
            lots = self._lots_with_execution_reserve(
                approved_total_risk,
                risk_frac,
                entry_price,
                sl_price,
            )
            self._last_execution_reserve_usd = float(
                self.trading_policy.execution_reserve_usd
            ) + self._modeled_execution_reserve_usd(lots)
            return lots
        requested_total_risk = self._risk_budget_usd(risk_frac)
        per_trade_limit = min(
            requested_total_risk,
            max(0.0, float(self.max_loss_per_trade_usd)),
            self.guardrails.risk_per_trade_limit_for(self.account),
        )
        approved_total_risk = per_trade_limit
        self._last_approved_risk_usd = approved_total_risk
        lots = self._lots_with_execution_reserve(
            approved_total_risk,
            risk_frac,
            entry_price,
            sl_price,
        )
        self._last_execution_reserve_usd = self._modeled_execution_reserve_usd(lots)
        return lots

    def _lots_with_execution_reserve(
        self,
        total_risk_budget_usd: float,
        risk_frac: float,
        entry_price: float,
        sl_price: float,
    ) -> float:
        """Size stop exposure so stop loss plus modeled costs fit the budget.

        Args:
            total_risk_budget_usd: Total dollar budget covering stop loss and modeled costs.
            risk_frac: Agent-selected risk fraction.
            entry_price: Expected entry price.
            sl_price: Stop price.

        Returns:
            Lots within the configured lot bounds and step.
        """
        return compute_lots_with_execution_reserve(
            total_risk_budget_usd=total_risk_budget_usd,
            equity=self._sizing_equity(),
            risk_frac=risk_frac,
            entry_price=entry_price,
            sl_price=sl_price,
            contract_size=self.contract_size,
            execution_reserve_per_lot=self._modeled_execution_reserve_usd(1.0),
            min_lot=self.min_lot,
            max_lot=self.max_lot,
            point_value=self.cost_model.point_value,
            lot_step=self.lot_step,
        )

    def _actual_risk_usd(self, stop_distance: float) -> float:
        """Return the dollar risk the filled position really carries, in account currency.

        Uses the broker's accepted size rather than the requested budget, so the logged number is
        what a stop would cost.

        Args:
            stop_distance: Entry-to-stop distance in price units.

        Returns:
            Risk in account currency; NaN when there is no open position or the stop distance is
            not finite and positive.
        """
        pos = self.position
        if pos is None or not np.isfinite(stop_distance) or stop_distance <= 0.0:
            return float("nan")
        return stop_loss_risk_usd(
            stop_distance, pos.size, self.contract_size, self.cost_model.point_value
        )

    def _eod_adverse_cut_usd(self, pos: Position) -> float:
        """Return the dollar adverse excursion that fires the intraday max-loss guard.

        The guard must never sit inside the trade's own structural stop, or a position sized to
        risk ``ftmo.risk_per_trade_limit`` gets flattened at half that risk and never reaches its
        target. When ``respect_planned_risk`` is on, the cutoff is the larger of the configured cap
        and ``planned_risk_mult`` times the loss the position would take at its structural stop.

        Args:
            pos: Open position.

        Returns:
            Cutoff in account currency.
        """
        return adverse_position_loss_limit_usd(
            self._eod_max_loss_usd,
            float(pos.planned_risk_usd or 0.0),
            respect_planned_risk=self._eod_respect_planned_risk,
            planned_risk_multiplier=self._eod_planned_risk_mult,
        )

    def _entry_risk_capacity_allows(
        self,
        entry_price: float,
        sl_price: float | None,
        lots: float,
        has_levels: bool,
    ) -> bool:
        """Return whether a sized entry fits the approved risk under repeated-payout rules.

        Outside repeated-payout mode, or without stop and target levels, the entry is always allowed.
        Otherwise the entry is rejected as ``risk_capacity`` when lots or approved risk are not
        positive, and as ``risk_rounding_cap`` when stop risk plus the modeled execution reserve
        exceeds the approved risk by more than 1e-9. Updates the recorded execution reserve.

        Args:
            entry_price: Expected entry price.
            sl_price: Stop price; required when ``has_levels`` is true.
            lots: Sized position in lots.
            has_levels: Whether the entry has a stop and target.

        Returns:
            ``True`` if the entry may proceed.
        """
        if has_levels and self.repeated_payout_policy:
            assert sl_price is not None
            approved_risk = float(self._last_approved_risk_usd)
            modeled_risk = stop_loss_risk_usd(
                entry_price - float(sl_price),
                lots,
                self.contract_size,
                self.cost_model.point_value,
            )
            modeled_execution = self._modeled_execution_reserve_usd(lots)
            self._last_execution_reserve_usd = (
                float(self.trading_policy.execution_reserve_usd) + modeled_execution
            )
            if lots <= 0.0 or approved_risk <= 0.0:
                self._reject("risk_capacity")
                return False
            if modeled_risk + modeled_execution > approved_risk + 1e-9:
                self._reject("risk_rounding_cap")
                return False
        return True
