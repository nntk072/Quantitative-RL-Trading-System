"""Focused simulation execution service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trading.execution import Position

from ..market_view import BarView
from ..mixin_base import RuntimeMixinBase


class EmaExitRuntimeMixin(RuntimeMixinBase):
    """Apply EMA-based exits using the environment's indexed market data."""

    position: Position | None

    def _ema21_at(self, idx: int) -> float:
        """Return ``ema_21`` at bar ``idx`` from the bundle or the feature matrix.

        Args:
            idx: Bar index.

        Returns:
            The value, or NaN when ``idx`` is out of range, the column is missing, or the value is NaN.
        """
        if idx < 0 or idx >= self._n_bars:
            return float("nan")
        if self._bundle_arrays is not None:
            value = self._bundle_arrays["ema_21"][idx]
            return float(value) if not np.isnan(value) else float("nan")
        if "ema_21" not in self._features_col_to_idx:
            return float("nan")
        value = self._features_arr[idx, self._features_col_to_idx["ema_21"]]
        if pd.isna(value):
            return float("nan")
        return float(value)

    def _maybe_ema_exit(self, bar: BarView, idx: int, log_time: Any) -> None:
        """Close an EMA-21 trade after 1R of favorable travel when the bar closes across the EMA.

        A long exits when the bar close is strictly below ``ema_21``; a short when it is strictly
        above. Favorable excursion (high above entry for longs, low below entry for shorts) must have
        reached the stop distance (inclusive), and the stop check runs before this. With a runner
        fraction, the EMA exit applies only after the structural target ladder has completed. The
        close fills at the active step quote, a sampled tick quote under tick execution, or else the
        bar quote, one step after ``log_time``. Mutates the position, trade log and account.

        Args:
            bar: Completed market bar.
            idx: Bar index.
            log_time: Time recorded as the decision time of the exit.
        """
        pos = self.position
        if pos is None or pos.exit_mode != "ema_21":
            return
        runner_fraction = float(getattr(pos, "ema_runner_fraction", 0.0))
        # In the opt-in runner policy, EMA can manage only the size left
        # after the agent's configured structural TP ladder has completed.
        if runner_fraction > 0.0 and (
            pos.tp_hit_mask == 0
            or any(getattr(pos, f"tp{slot}_price") is not None for slot in (1, 2, 3))
        ):
            return
        risk = float(pos.stop_distance)
        if risk <= 1e-12:
            return
        if pos.direction == 1:
            favorable = float(bar.high) - float(pos.entry_price)
            crossed = float(bar.close) < self._ema21_at(idx)
        else:
            favorable = float(pos.entry_price) - float(bar.low)
            crossed = float(bar.close) > self._ema21_at(idx)
        pos.best_favorable = max(float(pos.best_favorable), favorable)
        if pos.best_favorable + 1e-12 < risk or not crossed or not np.isfinite(self._ema21_at(idx)):
            return
        execution = getattr(self, "_active_step_execution", None)
        if execution is not None:
            quote = execution["quote"]
            fill_quote = (quote.bid, quote.ask)
            fill_time = quote.tick_time
            execution_meta = dict(execution["metadata"])
        elif (
            getattr(self, "tick_execution_required", False)
            or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
        ):
            next_market_idx = idx + 1
            order_time = (
                self._bar_time(next_market_idx)
                if next_market_idx < self._n_bars
                else pd.Timestamp(log_time) + pd.Timedelta(minutes=self._minutes_per_step)
            )
            quote, execution_meta = self._resolve_randomized_tick_quote(
                order_time, uncapped_wait=True
            )
            fill_quote = (quote.bid, quote.ask)
            fill_time = quote.tick_time
        else:
            fill_quote = self._bar_quote(bar)
            fill_time = log_time + pd.Timedelta(minutes=self._minutes_per_step)
            execution_meta = {}
        pnl, fill_price = self._close_at_quote(pos, fill_quote, tick_fill=True)
        record = {
            "type": "close",
            "pnl": pnl,
            "price": fill_price,
            "reason": "ema_21_exit",
            "fill_quote_source": "tick" if execution_meta else "bar_close",
            "bar": idx,
            "time": fill_time,
            "decision_time": log_time,
            "fill_time": fill_time,
            "equity": self.account.equity,
            **execution_meta,
        }
        self._stamp_exit(record, fill_price)
        self.trade_log.append(record)
        self.position = None
        self.sessions_with_trades.add(self._current_session_id())
        self._note_close(pnl)
