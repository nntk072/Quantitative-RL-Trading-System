"""Focused simulation transition service."""

from __future__ import annotations

from typing import Any

import pandas as pd

from market_data.loading.ticks import TickExecutionUnavailable, last_tick_quote_before
from trading.execution import Position

from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase
from ..timebase import BAR_TIME_TZ


class StepAccountingRuntimeMixin(RuntimeMixinBase):
    """Record realized step outcomes for account and evaluation bookkeeping."""

    position: Position | None

    def _liquidate_position_at_episode_end(
        self, bar: BarView, bar_time: Any, *, reason: str = "data_end"
    ) -> None:
        """Close any open position at the end of the episode and log an ``eod_close`` row.

        In tick mode the position closes at the last tick of the final minute of data; with no
        tick in that minute, or in non-tick mode, it closes at the final bar's quote. Does nothing
        when no position is open.

        Args:
            bar: Final market bar used when no tick fill is required.
            bar_time: Timestamp of the final policy bar.
            reason: Terminal close reason recorded in the trade ledger.

        Raises:
            TickExecutionUnavailable: If tick-only fills are required and no ``TickBook`` is set.
        """
        position = self.position
        if position is None:
            return

        terminal_time = pd.Timestamp(bar_time) + pd.Timedelta(minutes=self._minutes_per_step)
        execution_meta: dict[str, Any] = {}
        tick_fill = bool(self.tick_execution_required or self.randomized_fill_latency_ms > 0.0)
        last_tick = (
            last_tick_quote_before(self._tickbook, terminal_time, pd.Timedelta(minutes=1))
            if tick_fill and self._tickbook is not None
            else None
        )
        if last_tick is not None:
            # Close at the last tick of the final minute of data, as the event-driven engine does.
            fill_quote = (float(last_tick.bid), float(last_tick.ask))
            fill_time = pd.Timestamp(last_tick.tick_time)
            quote_source = "tick"
            execution_meta = {
                "order_submission_time": last_tick.order_time,
                "execution_order_time": last_tick.order_time,
                "execution_arrival_time": last_tick.arrival_time,
                "execution_latency_ns": last_tick.latency_ns,
                "actual_tick_time": last_tick.tick_time,
                "fill_quote_source": "tick",
            }
        elif tick_fill and self._tickbook is None:
            raise TickExecutionUnavailable("tick-only fills require a TickBook")
        else:
            # No tick in the final minute: the final bar close, as in non-tick mode.
            fill_quote = self._bar_quote(bar)
            fill_time = terminal_time
            quote_source = "terminal_bar_close"

        pnl, fill_price = self._close_at_quote(position, fill_quote, tick_fill=True)
        record = {
            "type": "eod_close",
            "pnl": pnl,
            "price": fill_price,
            "reason": reason,
            "bar": self.step_idx,
            "time": fill_time,
            "decision_time": bar_time,
            "order_submission_time": terminal_time,
            "fill_time": fill_time,
            "fill_quote_source": quote_source,
            "equity": self.account.equity,
            **execution_meta,
        }
        self._stamp_exit(record, fill_price)
        self.trade_log.append(record)
        self.position = None
        self.sessions_with_trades.add(self._current_session_id())
        self._note_close(pnl)

    def _record_step_accounting(
        self,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        step_trade_log_start: int,
        done: bool,
        truncated: bool,
        hard_breach: bool = False,
    ) -> tuple[bool, Any, float, float, dict[str, float]]:
        """Close out one step: liquidate at episode end, value the account, and compute the reward.

        Liquidates any open position when this is the last data bar (``data_end``) or the
        step cap is reached before ``done``. Handles repeated-payout events, then stamps the
        equity curve with the latest fill time from this step's trade-log rows (or the bar end),
        records the step PnL including any payout withdrawn this step, and calls the reward
        function. An active peak-drawdown guard subtracts ``1.0`` from the reward.

        Args:
            bar: Current market bar.
            feat_row: Feature values for the current market bar.
            bar_time: Start time of the current bar.
            step_trade_log_start: Index into ``trade_log`` where this step's rows begin.
            done: Whether the episode terminated on this step.
            truncated: Whether the episode was truncated on this step.
            hard_breach: Whether a new hard risk event occurred on this transition.

        Returns:
            ``(done, valuation_time, pnl_step, reward, reward_parts)``; ``done`` becomes true on a
            repeated-payout terminal event.
        """
        data_end = self._ny_pos + 1 >= len(self._ny_indices)
        step_limit = (
            self.max_episode_steps is not None
            and self.episode_step_count + 1 >= self.max_episode_steps
        )
        if data_end or (step_limit and not done):
            self._liquidate_position_at_episode_end(
                bar,
                bar_time,
                reason="data_end" if data_end else "max_episode_steps",
            )

        payout_terminal = self._handle_repeated_payout(bar_time)
        if payout_terminal:
            done = True

        valuation_time = bar_time + pd.Timedelta(minutes=self._minutes_per_step)
        for event in self.trade_log[step_trade_log_start:]:
            event_time = event.get("fill_time")
            if event_time is None and event.get("time_precision") == "bar_interval":
                event_time = event.get("event_time_end")
            if event_time is not None:
                event_timestamp = pd.Timestamp(event_time)
                if event_timestamp.tzinfo is None:
                    event_timestamp = event_timestamp.tz_localize("UTC")
                event_timestamp = event_timestamp.tz_convert(BAR_TIME_TZ)
                valuation_time = event_timestamp
        self.equity_curve.append(self.account.equity)
        self.equity_times.append(valuation_time)
        pnl_step = (
            self.account.equity + float(self._payout_withdrawn_this_step) - self.equity_curve[-2]
        )
        self.pnl_history.append(pnl_step)

        reward = self._calculate_reward(
            pnl_step, bar, feat_row, done, truncated, hard_breach=hard_breach
        )
        reward_parts = {
            key: float(value) for key, value in getattr(self.reward_fn, "last_parts", {}).items()
        }
        if (
            self.peak_trailing_dd_limit > 0.0 or self._peak_eod_trailing_dd_limit_usd > 0.0
        ) and self._peak_dd_fired:
            # Penalize the percentage guard each active bar and the EOD guard
            # at its trigger boundary.
            reward -= 1.0
            part = "peak_eod_dd" if self._peak_eod_dd_locked else "peak_dd"
            reward_parts[part] = float(reward_parts.get(part, 0.0)) - 1.0
        return done, valuation_time, pnl_step, float(reward), reward_parts


__all__ = ["StepAccountingRuntimeMixin"]
