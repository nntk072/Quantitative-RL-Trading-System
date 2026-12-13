from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from trading.execution import Position
from trading.positions import reorder_remaining_targets
from trading.risk import (
    breakeven_stop_price,
    confirmed_swing_trailing_stop_price,
)

from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase
from ..position_constants import _PRICE_TOL, _SL_MODE_RANK, _TP_MODE_RANK


class PositionRuntimeMixin(RuntimeMixinBase):
    """Maintain position-level stop/target updates and trade state."""

    position: Position | None

    def _record_stop_update(
        self,
        pos: Position,
        previous: float | None,
        *,
        reference: str,
        reference_price: float | None,
        reason: str,
        buffer_points: float | None = None,
        event_time: Any = None,
        bar_idx: int | None = None,
    ) -> None:
        """Record a stop mutation with the first bar on which it applies.

        Nothing is logged when the stop did not change or the environment has no trade log. The
        effective time is the start of the bar after ``bar_idx``, since a stop moved on a bar cannot
        act on that bar's earlier prices.

        Args:
            pos: Position whose stop moved.
            previous: Stop price before the change.
            reference: Name of the level the new stop is anchored to.
            reference_price: Price of that level.
            reason: Why the stop moved.
            buffer_points: Stop buffer in points; defaults to the configured stop buffer.
            event_time: Time recorded on the event.
            bar_idx: Bar on which the move was decided.
        """
        if not hasattr(self, "trade_log") or previous == pos.sl_price:
            return
        effective_time = None
        if bar_idx is not None and bar_idx + 1 < self._n_bars:
            effective_time = self._bar_time(bar_idx + 1)
        self.trade_log.append(
            {
                "type": "sl_update",
                "position_id": pos.position_id,
                "time": event_time,
                "effective_time": effective_time,
                "direction": pos.direction,
                "previous_price": previous,
                "price": pos.sl_price,
                "reference": reference,
                "reference_price": reference_price,
                "buffer_points": (
                    getattr(self, "sl_buffer_pts", None) if buffer_points is None else buffer_points
                ),
                "reason": reason,
            }
        )

    def _apply_breakeven(
        self,
        pos: Position,
        favorable: float,
        *,
        event_time: Any = None,
        bar_idx: int | None = None,
    ) -> None:
        """Move the stop to breakeven once the trade has earned its risk.

        Only ever tightens toward entry: never widens a stop and never rewrites a stop that already
        sits at or beyond breakeven. Disabled when ``breakeven_trigger_r <= 0`` and applied at most
        once per position. Mutates the position and logs a stop update.

        Args:
            pos: Open position.
            favorable: Best favorable excursion in price points.
            event_time: Time recorded on the stop-update event.
            bar_idx: Bar on which the move was decided.
        """
        if self._breakeven_trigger_r <= 0.0 or pos.breakeven_done:
            return
        previous = pos.sl_price
        new_sl = breakeven_stop_price(
            direction=pos.direction,
            entry_price=pos.entry_price,
            initial_stop_price=(
                pos.sl_initial_price if pos.sl_initial_price is not None else pos.sl_price
            ),
            current_stop_price=pos.sl_price,
            best_favorable_points=favorable,
            trigger_r=self._breakeven_trigger_r,
            buffer_points=self._breakeven_buffer_pts,
        )
        if new_sl is None:
            return
        pos.sl_price = new_sl
        pos.breakeven_done = True
        self._record_stop_update(
            pos,
            previous,
            reference="entry",
            reference_price=pos.entry_price,
            reason="breakeven_trigger",
            buffer_points=self._breakeven_buffer_pts,
            event_time=event_time,
            bar_idx=bar_idx,
        )

    def _apply_trailing_stop(
        self,
        pos: Position,
        feat_row: FeatureRow | pd.Series | BarView | None,
        *,
        bar_idx: int | None = None,
        event_time: Any = None,
    ) -> None:
        """Tighten the stop only against a confirmed swing on the protective side.

        Swing feature values must already be available at the decision bar; the current tradeable
        bar close constrains stop geometry when known. Acts only for positions in ``trailing`` stop
        mode. Mutates the position and logs a stop update when the stop moved.

        Args:
            pos: Open position.
            feat_row: Feature row with ``last_swing_low``, ``last_swing_high`` and ``close``.
            bar_idx: Bar on which the move was decided.
            event_time: Time recorded on the stop-update event.
        """
        if pos.sl_mode != "trailing":
            return
        buf = self.sl_buffer_pts
        previous = pos.sl_price
        reference_name: str | None = None
        reference_price: float | None = None
        if pos.direction == 1:
            swing = self._finite(feat_row, "last_swing_low")
            if swing is not None:
                current = self._finite(feat_row, "close")
                new_sl = confirmed_swing_trailing_stop_price(
                    direction=pos.direction,
                    swing_price=swing,
                    current_close=current,
                    current_stop_price=pos.sl_price,
                    buffer_points=buf,
                )
                if new_sl is not None:
                    pos.sl_price = new_sl
                    reference_name = "last_swing_low"
                    reference_price = float(swing)
        elif pos.direction == -1:
            swing = self._finite(feat_row, "last_swing_high")
            if swing is not None:
                current = self._finite(feat_row, "close")
                new_sl = confirmed_swing_trailing_stop_price(
                    direction=pos.direction,
                    swing_price=swing,
                    current_close=current,
                    current_stop_price=pos.sl_price,
                    buffer_points=buf,
                )
                if new_sl is not None:
                    pos.sl_price = new_sl
                    reference_name = "last_swing_high"
                    reference_price = float(swing)
        if reference_name is not None and hasattr(self, "trade_log"):
            self._record_stop_update(
                pos,
                previous,
                reference=reference_name,
                reference_price=reference_price,
                reason="confirmed_swing",
                event_time=event_time,
                bar_idx=bar_idx,
            )

    def _reorder_tp_levels_safe(self, pos: Position) -> None:
        """Enforce remaining target ordering via the trading domain invariant.

        Mutates the position's target levels in place.

        Args:
            pos: Open position.
        """
        cost_model = getattr(self, "cost_model", None)
        point_size = float(getattr(cost_model, "point_size", _PRICE_TOL))
        reorder_remaining_targets(pos, point_size=point_size, price_tolerance=_PRICE_TOL)

    def _log_tp_update(
        self,
        pos: Position,
        *,
        slot: int,
        previous: float,
        price: float,
        reference: str,
        reference_price: float | None,
        reason: str,
        event_time: Any,
        bar_idx: int | None,
    ) -> None:
        """Record a target mutation and the first bar on which it can execute.

        Also stores ``reference`` on the position's slot reference attribute. Does nothing when the
        environment has no trade log.

        Args:
            pos: Position whose target moved.
            slot: Target slot, 1 to 3.
            previous: Target price before the change.
            price: New target price.
            reference: Name of the level the target is anchored to.
            reference_price: Price of that level.
            reason: Why the target moved.
            event_time: Time recorded on the event.
            bar_idx: Bar on which the move was decided.
        """
        if not hasattr(self, "trade_log"):
            return
        effective_time = None
        if bar_idx is not None and bar_idx + 1 < self._n_bars:
            effective_time = self._bar_time(bar_idx + 1)
        setattr(pos, f"tp{slot}_ref", reference)
        self.trade_log.append(
            {
                "type": "tp_update",
                "position_id": pos.position_id,
                "time": event_time,
                "effective_time": effective_time,
                "direction": pos.direction,
                "tp_slot": slot,
                "previous_price": previous,
                "price": price,
                "mode": pos.tp_mode,
                "reference": reference,
                "reference_price": reference_price,
                "reason": reason,
            }
        )

    def _apply_tp_breakeven(
        self,
        pos: Position,
        favorable: float,
        *,
        current_price: float | None = None,
        event_time: Any = None,
        bar_idx: int | None = None,
    ) -> None:
        """Pull the nearest unhit target to entry plus or minus alpha times the initial risk, at most once.

        This legacy ``breakeven`` target mode does not modify the stop. The target moves only when it
        tightens the target and the new level is still ahead of ``current_price``, so a level already
        crossed by the market is left unchanged to avoid a retroactive limit fill. Mutates the
        position and logs a target update.

        Args:
            pos: Open position.
            favorable: Best favorable excursion in price points (unused by the pull-back level).
            current_price: Current price; when ``None`` the still-ahead check passes.
            event_time: Time recorded on the update event.
            bar_idx: Bar on which the move was decided.
        """
        if not self.allow_agent_tp_mode or pos.tp_breakeven_done:
            return
        sl0 = pos.sl_initial_price if pos.sl_initial_price is not None else pos.sl_price
        if sl0 is None:
            return
        risk_pts = abs(pos.entry_price - float(sl0))
        if risk_pts <= 0:
            return
        alpha = self.tp_breakeven_alpha
        if pos.direction == 1:
            new_tp = pos.entry_price + alpha * risk_pts
        else:
            new_tp = pos.entry_price - alpha * risk_pts
        # Apply only to nearest active TP (tp1 if active, else tp2, else tp3)
        for slot, attr in enumerate(("tp1_price", "tp2_price", "tp3_price"), start=1):
            if pos.tp_hit_mask & (1 << (slot - 1)):
                continue
            current = getattr(pos, attr)
            if current is None:
                continue
            pos.tp_breakeven_done = True
            if pos.direction == 1:
                tightens = new_tp < float(current)
                still_ahead = current_price is None or new_tp > current_price
            else:
                tightens = new_tp > float(current)
                still_ahead = current_price is None or new_tp < current_price
            if tightens and still_ahead:
                setattr(pos, attr, new_tp)
                self._log_tp_update(
                    pos,
                    slot=slot,
                    previous=float(current),
                    price=float(new_tp),
                    reference="legacy_tp_pullback_initial_r_v1",
                    reference_price=float(sl0),
                    reason="favorable_excursion_reached_alpha_initial_r",
                    event_time=event_time,
                    bar_idx=bar_idx,
                )
            break  # only the nearest remaining, unhit slot can be pulled

    def _apply_tp_trailing(
        self,
        pos: Position,
        feat_row: Any,
        *,
        event_time: Any = None,
        bar_idx: int | None = None,
    ) -> None:
        """Extend only the nearest unhit target to a newer, executable swing.

        The candidate level is the confirmed swing rounded outward to a tick (up for longs, down for
        shorts). It is skipped when it is not beyond the current close, does not improve the slot, or
        would reach a later active slot's target (within half a tick), because that would discard the
        later slot's allocated quantity. Mutates the position and logs a target update.

        Args:
            pos: Open position.
            feat_row: Feature row with ``last_swing_high``, ``last_swing_low`` and ``close``.
            event_time: Time recorded on the update event.
            bar_idx: Bar on which the move was decided.
        """
        if not self.allow_agent_tp_mode or pos.tp_mode != "trailing":
            return
        reference: str
        if pos.direction == 1:
            swing = self._finite(feat_row, "last_swing_high")
            reference = "last_swing_high"
        elif pos.direction == -1:
            swing = self._finite(feat_row, "last_swing_low")
            reference = "last_swing_low"
        else:
            return
        if swing is None:
            return

        close = self._finite(feat_row, "close")
        cost_model = getattr(self, "cost_model", None)
        increment = float(getattr(cost_model, "point_size", _PRICE_TOL))
        if not np.isfinite(increment) or increment <= 0.0:
            increment = _PRICE_TOL
        scaled = float(swing) / increment
        candidate = (
            float(np.ceil(scaled - 1e-12) * increment)
            if pos.direction == 1
            else float(np.floor(scaled + 1e-12) * increment)
        )
        if close is not None and pos.direction * (candidate - close) <= 0:
            return

        # Target slot identities and allocated quantities are stable. One
        # confirmed swing updates only the nearest remaining slot; later legs
        # keep their original distinct references and ordering.
        for slot in (1, 2, 3):
            if pos.tp_hit_mask & (1 << (slot - 1)):
                continue
            attr = f"tp{slot}_price"
            old = getattr(pos, attr)
            if old is None:
                continue
            if pos.direction * (candidate - float(old)) > 0:
                # Do not let this slot overtake a later active slot. A target
                # update that would invalidate another slot would silently
                # discard its allocated quantity, so wait for a distinct
                # reference that preserves the original slot ordering.
                tol = max(_PRICE_TOL, increment / 2)
                for later_slot in range(slot + 1, 4):
                    if pos.tp_hit_mask & (1 << (later_slot - 1)):
                        continue
                    later = getattr(pos, f"tp{later_slot}_price")
                    if later is None:
                        continue
                    overtakes = (
                        candidate >= float(later) - tol
                        if pos.direction == 1
                        else candidate <= float(later) + tol
                    )
                    if overtakes:
                        return
                setattr(pos, attr, candidate)
                self._log_tp_update(
                    pos,
                    slot=slot,
                    previous=float(old),
                    price=candidate,
                    reference=reference,
                    reference_price=float(swing),
                    reason="new_confirmed_favorable_swing",
                    event_time=event_time,
                    bar_idx=bar_idx,
                )
            break
        self._reorder_tp_levels_safe(pos)

    def _apply_position_guards(
        self,
        bar: BarView,
        bar_time: Any,
        fill_bid: float,
        fill_ask: float,
        *,
        eod: bool,
        feat_row: FeatureRow | pd.Series | None = None,
        bar_idx: int | None = None,
        fill_time: Any | None = None,
    ) -> None:
        """Run the age, progress, stop-mode, target-mode and adverse-loss guards for a position.

        In order: close when the position is older than the maximum age (strictly greater); update
        the best favorable and adverse excursions from the bar; advance the stop and target modes
        forward only unless the agent overrode them; apply breakeven and trailing stops and
        target adjustments; update the stale-progress counter; close when the adverse notional
        reaches the end-of-day adverse cut (inclusive); and, on an end-of-day check, close when the
        stale counter reaches the configured bar count (inclusive). Mutates the position, and may
        close it.

        Args:
            bar: Completed market bar.
            bar_time: Start time of the bar.
            fill_bid: Bid used for a forced close.
            fill_ask: Ask used for a forced close.
            eod: Whether to apply the end-of-day stale-position check.
            feat_row: Feature row; the bar itself is used when ``None``.
            bar_idx: Bar index of the decision.
            fill_time: Fill time for a forced close.
        """
        pos = self.position
        if pos is None:
            return
        if pos.entry_timestamp is not None:
            age_h = (
                pd.Timestamp(cast(Any, bar_time)) - pd.Timestamp(cast(Any, pos.entry_timestamp))
            ).total_seconds() / 3600.0
            if age_h > self._eod_max_age_hours:
                self._force_close_guard(
                    fill_bid, fill_ask, "max_age", bar_time, fill_time=fill_time
                )
                return
        if pos.direction == 1:
            favorable = float(bar.high) - pos.entry_price
            adverse = pos.entry_price - float(bar.low)
        else:
            favorable = pos.entry_price - float(bar.low)
            adverse = float(bar.high) - pos.entry_price
        pos.mfe = max(pos.mfe, favorable)
        pos.mae = max(pos.mae, adverse)
        pos.best_favorable = max(pos.best_favorable, favorable)
        # Advance the SL mode state machine (monotonic: fixed → breakeven →
        # trailing).  An agent override (outside the defer band) locks the mode;
        # only the default state machine advances here, and only forward.
        if not pos.sl_mode_overridden:
            default_mode = self._default_sl_mode(pos)
            if _SL_MODE_RANK.get(default_mode, 0) > _SL_MODE_RANK.get(pos.sl_mode, 0):
                pos.sl_mode = default_mode
        if pos.sl_mode != "fixed":
            self._apply_breakeven(pos, pos.best_favorable, event_time=bar_time, bar_idx=bar_idx)
        self._apply_trailing_stop(
            pos,
            feat_row if feat_row is not None else bar,
            bar_idx=bar_idx,
            event_time=bar_time,
        )
        if self.allow_agent_tp_mode and not pos.tp_mode_overridden:
            default_tp = self._default_tp_mode(pos)
            if _TP_MODE_RANK.get(default_tp, 0) > _TP_MODE_RANK.get(pos.tp_mode, 0):
                pos.tp_mode = default_tp
        if self.allow_agent_tp_mode and pos.tp_mode != "fixed":
            self._apply_tp_breakeven(
                pos,
                pos.best_favorable,
                current_price=float(bar.close),
                event_time=bar_time,
                bar_idx=bar_idx,
            )
        if self.allow_agent_tp_mode:
            self._apply_tp_trailing(
                pos,
                feat_row if feat_row is not None else bar,
                event_time=bar_time,
                bar_idx=bar_idx,
            )
        thresh = self._eod_progress_atr * float(pos.entry_atr or 0.0)
        if thresh > 0.0 and (favorable - pos.last_progress_favorable) >= thresh:
            pos.last_progress_favorable = favorable
            pos.stale_counter = 0
        else:
            pos.stale_counter += 1
        notional_adverse = adverse * pos.size * self.contract_size * self.cost_model.point_value
        if notional_adverse >= self._eod_adverse_cut_usd(pos):
            self._force_close_guard(
                fill_bid, fill_ask, "eod_max_loss", bar_time, fill_time=fill_time
            )
            return
        if eod and pos.stale_counter >= self._eod_stale_bars:
            self._force_close_guard(fill_bid, fill_ask, "stale", bar_time, fill_time=fill_time)

    def _force_close_guard(
        self,
        fill_bid: float,
        fill_ask: float,
        reason: str,
        bar_time: Any,
        *,
        fill_time: Any | None = None,
    ) -> None:
        """Close the open position at a guard-selected quote and log an ``eod_close`` event.

        Under required tick execution the fill uses the first executable tick quote at the order
        time, with no quote-wait deadline. Does nothing when no position is open.

        Args:
            fill_bid: Bid for the close.
            fill_ask: Ask for the close.
            reason: Guard that fired, stored as the close reason.
            bar_time: Start time of the bar.
            fill_time: Time of the fill quote; defaults to one bar after ``bar_time`` for tick lookup.
        """
        if self.position is None:
            return
        execution_meta: dict[str, Any] = {}
        if getattr(self, "tick_execution_required", False):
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
        pnl, fill_price = self._close_at_quote(self.position, (fill_bid, fill_ask), tick_fill=True)
        record = {
            "type": "eod_close",
            "pnl": pnl,
            "price": fill_price,
            "reason": reason,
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
