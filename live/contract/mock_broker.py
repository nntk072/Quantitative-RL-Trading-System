"""Deterministic mock broker for paper and mock operation. It is not live connectivity evidence.

The mock keeps its own truth: orders it accepts, fills it executes, and positions it holds. Tests
and paper runs script its behaviour through ``script_*`` methods, including duplicate reports,
out-of-order sequences, partial fills, rejects, disconnects and stale quotes.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from live.contract.broker import BrokerError
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
    Side,
)


@dataclass
class _BrokerOrder:
    intent: OrderIntent
    broker_id: str
    remaining: int
    status: str = "accepted"


@dataclass
class MockBroker:
    """A scripted broker that implements :class:`live.contract.broker.BrokerAdapter`.

    Attributes:
        now_ns: The mock's clock, in UTC nanoseconds; set by the caller.
        connected: False during a scripted disconnect; calls then raise ``BrokerError``.
        fill_at_limit: When True, a limit order fills in full at its limit price on the next quote.
    """

    now_ns: int = 0
    connected: bool = True
    fill_at_limit: bool = True
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _seq: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _orders: dict[str, _BrokerOrder] = field(default_factory=dict)
    _quotes: list[MarketQuote] = field(default_factory=list)
    _reports: list[BrokerOrderReport] = field(default_factory=list)
    _executions: list[Execution] = field(default_factory=list)
    _positions: dict[str, int] = field(default_factory=dict)
    _balance: int = 0
    _last_message_ns: int = 0

    def _require_connected(self) -> None:
        """Raise BrokerError unless the broker is connected."""
        if not self.connected:
            raise BrokerError("broker disconnected")

    def _touch(self) -> None:
        """Record the current time as the last broker message time."""
        self._last_message_ns = self.now_ns

    def submit(self, intent: OrderIntent) -> str:
        """Accept an order and return its broker id. The order rests until a quote fills it.

        Args:
            intent: Order to accept.

        Returns:
            Broker-assigned order id.
        """
        self._require_connected()
        broker_id = f"B{next(self._ids):06d}"
        self._orders[broker_id] = _BrokerOrder(intent, broker_id, intent.lots)
        self._reports.append(
            BrokerOrderReport(
                broker_id,
                intent.client_order_id,
                "accepted",
                "",
                self.now_ns,
                self.now_ns,
                next(self._seq),
            )
        )
        self._touch()
        return broker_id

    def cancel(self, broker_order_id: str) -> None:
        """Cancel a resting order and report it canceled.

        Args:
            broker_order_id: Broker id of the order to cancel.
        """
        self._require_connected()
        order = self._orders.get(broker_order_id)
        if order is None or order.remaining == 0:
            raise BrokerError(f"no open order {broker_order_id}")
        order.status = "canceled"
        self._reports.append(
            BrokerOrderReport(
                broker_order_id,
                order.intent.client_order_id,
                "canceled",
                "canceled by client",
                self.now_ns,
                self.now_ns,
                next(self._seq),
            )
        )
        self._touch()

    def feed_quote(self, quote: MarketQuote) -> None:
        """Deliver a quote.

        Resting limit orders that cross it fill; market orders fill at the ask (buy) or bid (sell).

        Args:
            quote: Market quote to deliver.
        """
        self._require_connected()
        self._quotes.append(quote)
        self._touch()
        for order in list(self._orders.values()):
            if order.remaining == 0 or order.intent.symbol != quote.symbol:
                continue
            price = self._fill_price(order.intent, quote)
            if price is None:
                continue
            self._fill(order, price, quote.source_ns)

    def _fill_price(self, intent: OrderIntent, quote: MarketQuote) -> int | None:
        """Return the fill price for an intent against a quote, or None if it does not cross.

        Args:
            intent: Order to price.
            quote: Quote to fill against.

        Returns:
            Fill price in ticks, or None when the order does not cross the quote.
        """
        if intent.kind is OrderKind.MARKET:
            return quote.ask_ticks if intent.side is Side.BUY else quote.bid_ticks
        assert intent.limit_ticks is not None
        if not self.fill_at_limit:
            return None
        if intent.side is Side.BUY and quote.ask_ticks <= intent.limit_ticks:
            return intent.limit_ticks
        if intent.side is Side.SELL and quote.bid_ticks >= intent.limit_ticks:
            return intent.limit_ticks
        return None

    def _fill(self, order: _BrokerOrder, price: int, source_ns: int) -> None:
        """Record a full fill of the remaining lots at the given price.

        Args:
            order: Resting order to fill; its remaining lots are filled.
            price: Fill price in ticks.
            source_ns: Timestamp of the source event, in nanoseconds.
        """
        lots = order.remaining
        order.remaining = 0
        order.status = "filled"
        execution = Execution(
            execution_id=f"E{next(self._ids):06d}",
            broker_order_id=order.broker_id,
            client_order_id=order.intent.client_order_id,
            side=order.intent.side,
            lots=lots,
            price_ticks=price,
            source_ns=source_ns,
            receive_ns=self.now_ns,
            sequence=next(self._seq),
        )
        self._executions.append(execution)
        sign = 1 if order.intent.side is Side.BUY else -1
        self._positions[order.intent.symbol] = (
            self._positions.get(order.intent.symbol, 0) + sign * lots
        )

    def script_duplicate_last_execution(self) -> None:
        """Re-send the last fill report, as a broker may after a reconnect."""
        if self._executions:
            self._executions.append(self._executions[-1])

    def script_partial_fill(self, broker_order_id: str, lots: int, price_ticks: int) -> None:
        """Fill part of a resting order at ``price_ticks``.

        Args:
            broker_order_id: Broker id of the resting order.
            lots: Number of lots to fill.
            price_ticks: Fill price in ticks.
        """
        order = self._orders[broker_order_id]
        if not 0 < lots < order.remaining:
            raise BrokerError("partial fill must leave a positive remainder")
        order.remaining -= lots
        execution = Execution(
            execution_id=f"E{next(self._ids):06d}",
            broker_order_id=broker_order_id,
            client_order_id=order.intent.client_order_id,
            side=order.intent.side,
            lots=lots,
            price_ticks=price_ticks,
            source_ns=self.now_ns,
            receive_ns=self.now_ns,
            sequence=next(self._seq),
        )
        self._executions.append(execution)
        sign = 1 if order.intent.side is Side.BUY else -1
        self._positions[order.intent.symbol] = (
            self._positions.get(order.intent.symbol, 0) + sign * lots
        )

    def script_reject(self, intent: OrderIntent, reason: str) -> None:
        """Report an order rejected by the broker without accepting it.

        Args:
            intent: Order to reject.
            reason: Reason reported to the caller.
        """
        self._reports.append(
            BrokerOrderReport(
                f"R{next(self._ids):06d}",
                intent.client_order_id,
                "rejected",
                reason,
                self.now_ns,
                self.now_ns,
                next(self._seq),
            )
        )

    def script_disconnect(self) -> None:
        """Drop the connection: calls raise ``BrokerError`` until ``reconnect``."""
        self.connected = False

    def reconnect(self) -> None:
        """Restore the connection."""
        self.connected = True

    def poll_quotes(self) -> list[MarketQuote]:
        """Return and clear the quotes delivered since the last poll.

        Returns:
            Quotes delivered since the last poll, in order.
        """
        self._require_connected()
        out, self._quotes = self._quotes, []
        return out

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return and clear the order reports since the last poll.

        Returns:
            Order reports since the last poll, in order.
        """
        self._require_connected()
        out, self._reports = self._reports, []
        return out

    def poll_executions(self) -> list[Execution]:
        """Return and clear the fill reports since the last poll.

        Returns:
            Fill reports since the last poll, in order.
        """
        self._require_connected()
        out, self._executions = self._executions, []
        return out

    def positions(self) -> list[PositionSnapshot]:
        """Return the mock's positions as snapshots.

        Returns:
            The mock's positions.
        """
        self._require_connected()
        return [
            PositionSnapshot(symbol, lots, self.now_ns, self.now_ns)
            for symbol, lots in sorted(self._positions.items())
        ]

    def account(self) -> AccountSnapshot:
        """Return the mock's account; balance follows the caller's initial balance.

        Returns:
            The mock's account snapshot.
        """
        self._require_connected()
        return AccountSnapshot(self._balance, self._balance, self.now_ns, self.now_ns)

    def set_balance(self, balance_cents: int) -> None:
        """Set the mock account balance in cents.

        Args:
            balance_cents: New account balance, in cents.
        """
        self._balance = balance_cents

    def heartbeat_ns(self) -> int:
        """Return the local time of the last message from the mock.

        Returns:
            Local UTC time, in nanoseconds, of the last message from the mock.
        """
        return self._last_message_ns
