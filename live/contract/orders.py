"""Order state machine: local state moves only on broker truth, never on a local guess.

States: ``intent`` (decided, not sent) -> ``sent`` (submitted, no acknowledgement) -> ``acked``
(accepted by the broker) -> ``partially_filled`` -> ``filled``; or ``rejected``, ``canceled``,
``expired``. Duplicate and out-of-order reports are handled here: a report whose sequence is not
greater than the last applied sequence for that order is a duplicate and is ignored, and a report
that would move the order backwards (for example an acknowledgement after a fill) is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from live.contract.value_objects import Execution, OrderIntent


class OrderState(StrEnum):
    """Lifecycle state of one order as the runtime knows it."""

    INTENT = "intent"
    SENT = "sent"
    ACKED = "acked"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELED = "canceled"
    EXPIRED = "expired"


TERMINAL = frozenset(
    {OrderState.FILLED, OrderState.REJECTED, OrderState.CANCELED, OrderState.EXPIRED}
)
_ALLOWED: dict[OrderState, frozenset[OrderState]] = {
    OrderState.INTENT: frozenset({OrderState.SENT, OrderState.REJECTED}),
    OrderState.SENT: frozenset(
        {
            OrderState.ACKED,
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.REJECTED,
            OrderState.CANCELED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.ACKED: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.REJECTED,
            OrderState.CANCELED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.PARTIALLY_FILLED: frozenset(
        {OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELED, OrderState.EXPIRED}
    ),
    OrderState.FILLED: frozenset(),
    OrderState.REJECTED: frozenset(),
    OrderState.CANCELED: frozenset(),
    OrderState.EXPIRED: frozenset(),
}


class OrderError(ValueError):
    """An order transition or report that the contract refuses."""


@dataclass(slots=True)
class OrderRecord:
    """Local record of one order: its intent, state, broker id and filled quantity.

    Attributes:
        intent: The intent this order was created from.
        state: Current lifecycle state.
        broker_order_id: Broker identifier, once the broker reports one.
        filled_lots: Lots filled so far, from broker fill reports only.
        executions: Applied execution identifiers, the duplicate guard for fills.
        last_sequence: Highest broker sequence applied to this order.
        reason: Last broker reason text, for rejects and cancels.
    """

    intent: OrderIntent
    state: OrderState = OrderState.INTENT
    broker_order_id: str | None = None
    filled_lots: int = 0
    executions: set[str] = field(default_factory=set)
    last_sequence: int = -1
    reason: str = ""

    def transition(self, target: OrderState) -> None:
        """Move to ``target`` if the state machine allows it.

        Args:
            target: The next state.

        Raises:
            OrderError: If the transition is not allowed from the current state.
        """
        if target not in _ALLOWED[self.state]:
            raise OrderError(f"{self.intent.client_order_id}: {self.state} -> {target} refused")
        self.state = target

    def apply_execution(self, execution: Execution) -> bool:
        """Apply one fill report from the broker.

        Args:
            execution: The broker's fill report.

        Returns:
            True when the fill changed the order, False for a duplicate execution identifier.

        Raises:
            OrderError: If the fill would overfill the order, or the order is already terminal in a
                way that cannot take a fill.
        """
        if execution.execution_id in self.executions:
            return False
        if self.state in TERMINAL and self.state not in (OrderState.FILLED,):
            raise OrderError(f"{self.intent.client_order_id}: fill after {self.state}")
        if execution.side != self.intent.side:
            raise OrderError(
                f"{self.intent.client_order_id}: fill side differs from the order side"
            )
        if self.filled_lots + execution.lots > self.intent.lots:
            raise OrderError(f"{self.intent.client_order_id}: fill would overfill the order")
        self.executions.add(execution.execution_id)
        self.filled_lots += execution.lots
        self.last_sequence = max(self.last_sequence, execution.sequence)
        target = (
            OrderState.FILLED
            if self.filled_lots == self.intent.lots
            else OrderState.PARTIALLY_FILLED
        )
        if target != self.state:
            self.transition(target)
        return True

    def apply_status(self, status: OrderState, sequence: int, reason: str = "") -> bool:
        """Apply a non-fill status report from the broker (ack, reject, cancel, expiry).

        Args:
            status: The reported state.
            sequence: Broker sequence of the report.
            reason: Free text from the broker.

        Returns:
            True when the report changed the order, False for a duplicate or stale report.

        Raises:
            OrderError: If the report would move the order backwards.
        """
        if sequence <= self.last_sequence:
            return False
        if self.state in TERMINAL:
            return False
        self.transition(status)
        self.last_sequence = sequence
        self.reason = reason
        return True
