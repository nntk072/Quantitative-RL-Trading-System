"""Broker-neutral adapter protocol. The runtime talks to brokers only through this interface.

An adapter maps its platform's messages onto the types in ``live.contract.types``, keeps the broker
order id, and reports every failure as an exception so the runtime can fail closed. Vendor objects do
not cross this boundary.
"""

from __future__ import annotations

from typing import Protocol

from live.contract.types import (
    AccountSnapshot,
    BrokerOrderReport,
    Execution,
    MarketQuote,
    OrderIntent,
    PositionSnapshot,
)


class BrokerError(RuntimeError):
    """A broker call failed. The runtime treats every broker error as fail-closed."""


class BrokerAdapter(Protocol):
    """The operations the live runtime needs from a broker."""

    def submit(self, intent: OrderIntent) -> str:
        """Submit an order and return the broker order id.

        Args:
            intent: The admitted intent.

        Returns:
            The broker's order identifier.

        Raises:
            BrokerError: If the broker refuses or cannot be reached.
        """

    def cancel(self, broker_order_id: str) -> None:
        """Cancel an open order.

        Args:
            broker_order_id: The broker identifier of the order.

        Raises:
            BrokerError: If the cancel cannot be sent.
        """

    def poll_quotes(self) -> list[MarketQuote]:
        """Return the market quotes received since the last call, in order."""

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return the order status reports received since the last call, in order."""

    def poll_executions(self) -> list[Execution]:
        """Return the fill reports received since the last call, in order."""

    def positions(self) -> list[PositionSnapshot]:
        """Return the broker's current positions."""

    def account(self) -> AccountSnapshot:
        """Return the broker's current account view."""

    def heartbeat_ns(self) -> int:
        """Return the local time of the last message from the broker, in UTC nanoseconds."""
