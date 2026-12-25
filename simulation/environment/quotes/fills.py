"""Focused simulation execution service."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal, cast

from trading.execution import (
    FILL_COST_PROVENANCE_SCHEMA_VERSION,
    adverse_points_vs_reference,
    adverse_tick_fill_quote,
    bar_stop_fill_quote,
    protective_level_fill_quote,
    quote_from_bar_price,
)

from ..futures_execution import FuturesDepthBook
from ..market_view import BarView
from ..mixin_base import RuntimeMixinBase


class FillQuoteRuntimeMixin(RuntimeMixinBase):
    """Select fill quotes and apply configured bid/ask-side slippage."""

    _pending_fill_cost_provenance: dict[str, Any] | None
    _last_fill_slippage: float

    def _fill_reference_price(self) -> float:
        """Close of the current bar: the reference for market exits with no level.

        Returns:
            Close price of the bar at ``step_idx``.
        """
        return float(self._bar_at(self.step_idx).close)

    def _adverse_tick_fill_quote(
        self,
        quote: tuple[float, float],
        direction: int,
        *,
        opening: bool,
        reference: float | None = None,
    ) -> tuple[float, float]:
        """Worsen only the transacted bid/ask side by the tick move, capped.

        The slippage is the adverse distance of the fill tick from ``reference``
        (see ``adverse_points_vs_reference``), capped at ``tick_fill_slippage_points``.
        Without a tick book there is no tick move, so the cap is applied as a fixed
        conservative fill. The applied amount is kept in ``_last_fill_slippage``.

        Args:
            quote: Executable bid/ask at the fill tick.
            direction: Signed trade direction: 1 for long and -1 for short.
            opening: Whether the quote opens the position.
            reference: Reference price; default is the current bar's close.

        Returns:
            Bid/ask after the adverse adjustment.
        """
        cap = float(getattr(self, "tick_fill_slippage_points", 0.0))
        if getattr(self, "_tickbook", None) is None:
            slippage = cap
        else:
            ref = self._fill_reference_price() if reference is None else float(reference)
            slippage = min(
                cap,
                adverse_points_vs_reference(quote, direction, ref, opening=opening),
            )
        self._last_fill_slippage = slippage
        return adverse_tick_fill_quote(quote, direction, slippage, opening=opening)

    def _close_at_quote(
        self,
        position: Any,
        quote: tuple[float, float],
        *,
        size: float | None = None,
        contracts: int | None = None,
        tick_fill: bool = False,
        reference: float | None = None,
        exit_depth_book: FuturesDepthBook | None = None,
        order_arrival_time_ns: int | None = None,
    ) -> tuple[float, float]:
        """Close at a selected quote, applying tick-based market slippage once.

        Records fill cost provenance (pre- and post-slippage quotes and the slippage applied) for
        the close row, then closes through the broker.

        Args:
            position: Position to close.
            quote: ``(bid, ask)`` to close against.
            size: Lots to close; the whole position when ``None``.
            contracts: Exact futures contract quantity to close.
            tick_fill: Whether this execution is a market fill that pays adverse slippage.
                Limit fills (targets) pass False.
            reference: Level the market exit is measured from (stop or breakeven level);
                default is the current bar's close.
            exit_depth_book: Identified, contiguous as-of depth snapshot for a futures
                exit. Futures exits refuse to use a quote without this finite book.
            order_arrival_time_ns: Exact timestamp at which the futures exit reaches
                matching; required to check book availability and age.

        Returns:
            The broker's ``(pnl, fill_price)`` for the close.
        """
        incoming_quote = tuple(map(float, quote))
        slippage_points = 0.0
        if tick_fill and self.asset_class != "futures":
            quote = self._adverse_tick_fill_quote(
                quote, int(position.direction), opening=False, reference=reference
            )
            slippage_points = float(self._last_fill_slippage)
        broker_quote = tuple(map(float, quote))
        broker_size = size
        broker_contracts = contracts
        exit_fill_levels: tuple[tuple[int, int], ...] | None = None
        futures_exit_book_metadata: dict[str, Any] | None = None
        if self.asset_class == "futures":
            if not isinstance(exit_depth_book, FuturesDepthBook):
                raise ValueError("futures close requires an identified finite-depth exit book")
            if type(order_arrival_time_ns) is not int or order_arrival_time_ns < 0:
                raise ValueError("futures close requires an exact order-arrival timestamp")
            profile = getattr(self.broker, "futures_execution_profile", None)
            if profile is None:
                raise ValueError("futures close is missing its execution profile")
            if exit_depth_book.instrument_id != profile.instrument.instrument_id:
                raise ValueError("futures exit book instrument differs from the execution profile")
            try:
                quote_ticks = tuple(
                    Fraction(Decimal(str(value))) / profile.instrument.tick_size
                    for value in broker_quote
                )
            except (InvalidOperation, ValueError, ZeroDivisionError) as exc:
                raise ValueError("futures exit quote is not on its exact tick grid") from exc
            if any(value.denominator != 1 for value in quote_ticks):
                raise ValueError("futures exit quote is not on its exact tick grid")
            best_bid_ticks = max(
                level.price_ticks for level in exit_depth_book.levels if level.side == "bid"
            )
            best_ask_ticks = min(
                level.price_ticks for level in exit_depth_book.levels if level.side == "ask"
            )
            if tuple(value.numerator for value in quote_ticks) != (
                best_bid_ticks,
                best_ask_ticks,
            ):
                raise ValueError("futures exit quote differs from the matching-book top of book")
            requested_contracts = self.broker.requested_futures_close_contracts(
                position, size=size, contracts=contracts
            )
            side: Literal["buy", "sell"] = "sell" if int(position.direction) > 0 else "buy"
            sweep = exit_depth_book.sweep_market_order(
                side,
                requested_contracts,
                order_arrival_time_ns=order_arrival_time_ns,
                max_book_age_ns=profile.max_quote_age_ns,
            )
            if sweep.filled_contracts <= 0:
                raise ValueError("futures exit book has no executable depth")
            exit_fill_levels = tuple((fill.price_ticks, fill.contracts) for fill in sweep.fills)
            broker_size = None
            broker_contracts = sweep.filled_contracts
            futures_exit_book_metadata = {
                "instrument_id": exit_depth_book.instrument_id,
                "source_id": exit_depth_book.source_id,
                "channel_id": exit_depth_book.channel_id,
                "reset_epoch": exit_depth_book.reset_epoch,
                "snapshot_sequence": exit_depth_book.snapshot_sequence,
                "source_sequence": exit_depth_book.source_sequence,
                "event_index": exit_depth_book.event_index,
                "source_time_ns": exit_depth_book.source_time_ns,
                "received_at_ns": exit_depth_book.received_at_ns,
                "available_at_ns": exit_depth_book.available_at_ns,
                "order_arrival_time_ns": order_arrival_time_ns,
                "requested_contracts": requested_contracts,
                "filled_contracts": sweep.filled_contracts,
                "cancelled_contracts": sweep.cancelled_contracts,
                "exit_fill_levels": exit_fill_levels,
            }
        self._pending_fill_cost_provenance = {
            "fill_cost_provenance_schema_version": FILL_COST_PROVENANCE_SCHEMA_VERSION,
            "pre_execution_quote_bid": incoming_quote[0],
            "pre_execution_quote_ask": incoming_quote[1],
            "broker_execution_quote_bid": broker_quote[0],
            "broker_execution_quote_ask": broker_quote[1],
            "slippage_points_applied_here": slippage_points if tick_fill else 0.0,
            "slippage_applied_here": bool(tick_fill and slippage_points > 0.0),
            "slippage_application_mode": (
                "transacted_side" if tick_fill and slippage_points > 0.0 else "none"
            ),
        }
        if futures_exit_book_metadata is not None:
            self._pending_fill_cost_provenance["futures_exit_book"] = futures_exit_book_metadata
        transition = getattr(self, "_futures_simulator_account_transition", None)
        if self.asset_class == "futures" and transition is not None:
            old_account = self.account
            old_environment_position = self.position
            old_position = deepcopy(position)
            old_pending_position = getattr(self, "_pending_futures_closed_position", None)
            staged_account = deepcopy(self.account)
            staged_position = deepcopy(position)
            result = cast(
                tuple[float, float],
                self.broker.close_position(
                    staged_account,
                    staged_position,
                    quote,
                    size=broker_size,
                    contracts=broker_contracts,
                    exit_fill_levels=exit_fill_levels,
                ),
            )

            def publish_environment() -> None:
                """Publish the staged account and position state after commit."""
                self.account = staged_account
                for field in fields(position):
                    setattr(position, field.name, getattr(staged_position, field.name))
                if staged_position.size <= 0.0:
                    # Publish the flat environment pointer in the same commit
                    # that releases risk and margin. _stamp_exit consumes the
                    # pending closed position for trade provenance afterward.
                    self._pending_futures_closed_position = position
                    self.position = None

            def rollback_environment() -> None:
                """Restore the prior account, position, and close bookkeeping."""
                self.account = old_account
                for field in fields(position):
                    setattr(position, field.name, getattr(old_position, field.name))
                self.position = old_environment_position
                self._pending_futures_closed_position = old_pending_position

            if not transition.commit_close(
                position,
                staged_position,
                staged_account,
                publish_environment=publish_environment,
                rollback_environment=rollback_environment,
            ):
                raise RuntimeError("futures simulator close state changed before commit")
            return result
        if self.asset_class == "futures":
            result = self.broker.close_position(
                self.account,
                position,
                quote,
                size=broker_size,
                contracts=broker_contracts,
                exit_fill_levels=exit_fill_levels,
            )
        else:
            result = self.broker.close_position(
                self.account,
                position,
                quote,
                size=broker_size,
                contracts=broker_contracts,
            )
        return cast(tuple[float, float], result)

    def _open_at_quote(
        self,
        quote: tuple[float, float],
        lots: float,
        direction: int,
        *,
        tick_fill: bool = False,
    ) -> Any:
        """Open at a selected quote, applying adverse slippage once for market fills.

        Args:
            quote: ``(bid, ask)`` to open against.
            lots: Position size in lots.
            direction: Signed trade direction: 1 for long and -1 for short.
            tick_fill: Whether to apply adverse tick slippage to the quote.

        Returns:
            The position opened by the broker.
        """
        if tick_fill:
            quote = self._adverse_tick_fill_quote(quote, direction, opening=True)
        return self.broker.open_position(self.account, quote, lots, direction)

    def _sl_tp_fill_quote(self, direction: int, hit_price: float) -> tuple[float, float]:
        """Return the bid/ask that closes at ``hit_price``, worsened only by adverse slippage.

        Longs sell the bid and shorts buy the ask, so that side is the stop or target. The other
        side is one model spread away so ``Broker.close_position`` still sees a two-sided quote.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            hit_price: Stop or target price that was reached.

        Returns:
            ``(bid, ask)``.
        """
        return protective_level_fill_quote(direction, hit_price, self.cost_model)

    def _stop_fill_quote(
        self, bar: BarView, direction: int, stop_price: float
    ) -> tuple[float, float]:
        """Price a bar stop at its level unless the bar opens through it.

        Args:
            bar: Bar whose open and spread are used.
            direction: Signed trade direction: 1 for long and -1 for short.
            stop_price: Stop level.

        Returns:
            ``(bid, ask)`` for the stop fill.
        """
        return bar_stop_fill_quote(
            direction,
            stop_price,
            float(bar.open),
            float(bar.spread),
            self.cost_model,
        )

    def _bar_quote(self, bar: BarView) -> tuple[float, float]:
        """Return ``(bid, ask)`` from a bar's close using the cost model.

        The bar's raw ``spread`` column is in MT5 broker points, not price units, so it is scaled by
        ``point_size`` before being used as a price-unit spread.

        Args:
            bar: Bar whose close and spread are used.

        Returns:
            ``(bid, ask)``.
        """
        return quote_from_bar_price(self.cost_model, float(bar.close), float(bar.spread))

    def _bar_open_quote(self, bar: BarView) -> tuple[float, float]:
        """Return an executable ``(bid, ask)`` from a bar's opening price and spread.

        Args:
            bar: Bar whose open and spread are used.

        Returns:
            ``(bid, ask)``.
        """
        return quote_from_bar_price(self.cost_model, float(bar.open), float(bar.spread))
