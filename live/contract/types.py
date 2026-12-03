"""Message types of the live execution contract.

Every external message carries its source timestamp and the local receive timestamp, both in UTC
nanoseconds, plus a sequence number. Prices are integer ticks and quantities are integer lots, so
no float rounding can change an order. Types are frozen dataclasses; the state lives in the runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Side(StrEnum):
    """Direction of an order or a position."""

    BUY = "buy"
    SELL = "sell"


class OrderKind(StrEnum):
    """Order type. Only market and limit orders are part of the v1 contract."""

    MARKET = "market"
    LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """A request to trade, produced by the decision layer and checked by the risk gate.

    Attributes:
        client_order_id: Local identifier; unique per run. Doubles as the idempotency key.
        symbol: Broker-neutral instrument name.
        side: Buy or sell.
        kind: Market or limit.
        lots: Positive integer lots.
        limit_ticks: Limit price in ticks; required for limit orders, forbidden for market orders.
        created_ns: UTC nanoseconds when the decision was made.
        expires_ns: UTC nanoseconds after which an unfilled intent must not be sent; 0 for none.
    """

    client_order_id: str
    symbol: str
    side: Side
    kind: OrderKind
    lots: int
    limit_ticks: int | None
    created_ns: int
    expires_ns: int = 0


@dataclass(frozen=True, slots=True)
class MarketQuote:
    """One bid and ask quote from the market stream."""

    symbol: str
    bid_ticks: int
    ask_ticks: int
    source_ns: int
    receive_ns: int
    sequence: int


@dataclass(frozen=True, slots=True)
class Execution:
    """One fill report from the broker.

    Attributes:
        execution_id: Broker's identifier for this fill; the duplicate key.
        broker_order_id: Broker's identifier of the order that filled.
        client_order_id: Local identifier of that order, when the broker echoes it.
        side: Buy or sell.
        lots: Filled lots, positive.
        price_ticks: Fill price in ticks.
        source_ns: Broker timestamp of the fill.
        receive_ns: Local receive timestamp.
        sequence: Broker sequence number of the report stream.
    """

    execution_id: str
    broker_order_id: str
    client_order_id: str | None
    side: Side
    lots: int
    price_ticks: int
    source_ns: int
    receive_ns: int
    sequence: int


@dataclass(frozen=True, slots=True)
class BrokerOrderReport:
    """A broker's status report for one order (acknowledgement, reject, cancel, expiry)."""

    broker_order_id: str
    client_order_id: str
    status: str
    reason: str
    source_ns: int
    receive_ns: int
    sequence: int


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    """The broker's view of one position, in signed lots."""

    symbol: str
    net_lots: int
    source_ns: int
    receive_ns: int


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    """The broker's account view: balance and equity in integer cents."""

    balance_cents: int
    equity_cents: int
    source_ns: int
    receive_ns: int
