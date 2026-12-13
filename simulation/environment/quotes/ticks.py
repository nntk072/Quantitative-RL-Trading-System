"""Focused simulation execution service."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

from market_data.loading.ticks import (
    TickExecutionUnavailable,
    event_keyed_execution_rng,
    nearest_tick_execution,
    resolve_tick_execution,
    resolve_tick_exit,
)

from ..mixin_base import RuntimeMixinBase


class TickQuoteRuntimeMixin(RuntimeMixinBase):
    """Resolve delayed tick quotes for exits and randomized fills."""

    def _tick_exit_quote(
        self, bar_time: pd.Timestamp
    ) -> tuple[str, tuple[float, float], pd.Timestamp, dict[str, Any]] | None:
        """Return the delayed tick quote for a stop or target, or ``None`` to use the level.

        Under required or randomized tick execution the first stop or target crossing and its
        latency-delayed quote come from the tick book; otherwise the legacy fixed ``fill_delay_ms``
        lookup is used. Only ticks after the position's entry time count.

        Args:
            bar_time: Start time of the bar being checked.

        Returns:
            ``(kind, (bid, ask), tick_time, execution_metadata)``, or ``None`` when there is no tick
            book, position, protective level or crossing.
        """
        book = self._tickbook
        pos = self.position
        if book is None or pos is None:
            return None
        if pos.sl_price is None and pos.tp_price is None:
            return None
        if getattr(self, "tick_execution_required", False) or self.randomized_fill_latency_ms > 0:
            hit = resolve_tick_exit(
                book,
                pd.Timestamp(bar_time),
                int(pos.direction),
                None if pos.sl_price is None else float(pos.sl_price),
                None if pos.tp_price is None else float(pos.tp_price),
                self.np_random,
                bar_minutes=max(1, int(round(self._minutes_per_step))),
                max_latency_ns_exclusive=int(self.randomized_fill_latency_ms * 1_000_000),
                max_quote_wait_ns=None,
                earliest_time=(
                    None
                    if pos.entry_timestamp is None
                    else pd.Timestamp(cast(Any, pos.entry_timestamp))
                ),
                event_seed=int(self.np_random_seed),
                server_side_protective=bool(getattr(self, "server_side_protective_orders", False)),
            )
            if hit is None:
                return None
            quote = hit.quote
            meta = {
                "order_submission_time": hit.trigger_time,
                "execution_order_time": quote.order_time,
                "execution_arrival_time": quote.arrival_time,
                "execution_latency_ns": quote.latency_ns,
                "actual_tick_time": quote.tick_time,
                "fill_quote_source": "tick",
            }
            return hit.kind, (quote.bid, quote.ask), quote.tick_time, meta
        legacy_hit = book.delayed_exit_event(
            pd.Timestamp(bar_time),
            int(pos.direction),
            None if pos.sl_price is None else float(pos.sl_price),
            None if pos.tp_price is None else float(pos.tp_price),
            pd.Timedelta(milliseconds=self.fill_delay_ms),
            earliest_time=(
                None
                if pos.entry_timestamp is None
                else pd.Timestamp(cast(Any, pos.entry_timestamp))
            ),
        )
        if legacy_hit is None:
            return None
        kind, fill_time, bid, ask = legacy_hit
        return (
            kind,
            (bid, ask),
            fill_time,
            {
                "order_submission_time": pd.Timestamp(bar_time),
                "execution_order_time": pd.Timestamp(bar_time),
                "execution_arrival_time": pd.Timestamp(bar_time),
                "execution_latency_ns": 0,
                "actual_tick_time": fill_time,
                "fill_quote_source": "tick",
            },
        )

    def _resolve_randomized_tick_quote(
        self,
        order_time: pd.Timestamp,
        *,
        event_key: str | None = None,
        uncapped_wait: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        """Resolve the first eligible tick and return auditable execution fields.

        A configured latency of zero is an immediate tick lookup, not a candle fill. Positive values
        sample integer nanoseconds below the configured exclusive upper bound.

        Args:
            order_time: Time the order is submitted.
            event_key: Optional stable key used to make the latency draw independent
                of unrelated random-number draws.
            uncapped_wait: Whether this is a position exit. Exits have no quote-wait
                deadline; new-entry execution keeps the configured wait cap.

        Returns:
            ``(quote, execution_metadata)``.

        Raises:
            TickExecutionUnavailable: If there is no tick book or no executable quote.
        """
        if self._tickbook is None:
            raise TickExecutionUnavailable("tick-only execution requires a TickBook")
        rng = (
            self.np_random
            if event_key is None
            else event_keyed_execution_rng(int(self.np_random_seed), event_key)
        )
        quote = resolve_tick_execution(
            self._tickbook,
            pd.Timestamp(order_time),
            rng,
            max_latency_ns_exclusive=int(self.randomized_fill_latency_ms * 1_000_000),
            max_quote_wait_ns=(None if uncapped_wait else self.max_tick_quote_wait_ms * 1_000_000),
        )
        if quote is None and not uncapped_wait:
            # An uncapped wait is reserved for forced hard-risk liquidation.
            quote = nearest_tick_execution(
                self._tickbook,
                pd.Timestamp(order_time),
                max_gap_ns=(None if uncapped_wait else self.max_tick_quote_wait_ms * 1_000_000),
            )
        if quote is None:
            limit = "at or after" if uncapped_wait else f"within {self.max_tick_quote_wait_ms}ms of"
            raise TickExecutionUnavailable(f"no executable quote {limit} {order_time}")
        return quote, {
            "order_submission_time": quote.order_time,
            "execution_order_time": quote.order_time,
            "execution_arrival_time": quote.arrival_time,
            "execution_latency_ns": quote.latency_ns,
            "actual_tick_time": quote.tick_time,
            "fill_quote_source": "tick",
        }
