"""Schema v1 evaluation tables: decision, order, fill, risk and exit-reason rows, and their reconciliation.

The rows are plain values. :func:`reconcile` checks that the tables agree with each other: every
order follows a decision, every fill follows an order and does not exceed the ordered quantity,
every exit closes a known fill, and every risk row states a breach consistently with its limit.

This module is a candidate v1 schema. The ledger engine does not write these tables yet, and the
schema is not adopted: adoption is an owner decision (see the goal decisions log).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

EXIT_REASONS = frozenset(
    {
        "take_profit",
        "stop_loss",
        "session_end",
        "breach_flatten",
        "discretionary_exit",
        "end_of_data",
    }
)
ORDER_SIDES = frozenset({"BUY", "SELL"})


class ReconciliationError(ValueError):
    """Raised when the v1 tables disagree with each other."""


@dataclass(frozen=True)
class DecisionRow:
    """One policy decision at one step.

    Attributes:
        decision_id: Unique identifier.
        episode_id: Episode the decision belongs to.
        step: Step index within the episode.
        action: Action code the policy chose.
    """

    decision_id: str
    episode_id: str
    step: int
    action: str


@dataclass(frozen=True)
class OrderRow:
    """One order requested by a decision.

    Attributes:
        order_id: Unique identifier.
        decision_id: Decision that requested the order.
        side: ``BUY`` or ``SELL``.
        quantity: Requested quantity, positive.
    """

    order_id: str
    decision_id: str
    side: str
    quantity: float


@dataclass(frozen=True)
class FillRow:
    """One fill of an order.

    Attributes:
        fill_id: Unique identifier.
        order_id: Order that was filled.
        quantity: Filled quantity, positive.
        price: Fill price, finite and positive.
    """

    fill_id: str
    order_id: str
    quantity: float
    price: float


@dataclass(frozen=True)
class RiskRow:
    """One risk observation at one step.

    Attributes:
        risk_id: Unique identifier.
        episode_id: Episode the observation belongs to.
        step: Step index.
        measure: Name of the measured quantity.
        value: Observed value.
        limit: Limit the value is compared with.
        breached: Whether the value breached the limit.
        inclusive: True when a value equal to the limit is a breach (``value >= limit``), as the
            trailing-drawdown guardrail states it; otherwise a breach is ``value > limit``.
    """

    risk_id: str
    episode_id: str
    step: int
    measure: str
    value: float
    limit: float
    breached: bool
    inclusive: bool = False


@dataclass(frozen=True)
class ExitRow:
    """Why a fill's position was closed.

    Attributes:
        exit_id: Unique identifier.
        fill_id: Fill whose position was closed.
        reason: One of ``EXIT_REASONS``.
    """

    exit_id: str
    fill_id: str
    reason: str


@dataclass(frozen=True)
class EpisodeTables:
    """All v1 rows of one episode, as one unit to reconcile.

    Attributes:
        decisions: Decision rows.
        orders: Order rows.
        fills: Fill rows.
        risk: Risk rows.
        exits: Exit rows.
    """

    decisions: tuple[DecisionRow, ...]
    orders: tuple[OrderRow, ...]
    fills: tuple[FillRow, ...]
    risk: tuple[RiskRow, ...]
    exits: tuple[ExitRow, ...]


def _unique(rows: Iterable[object], key: str, label: str) -> dict[str, object]:
    """Index rows by identifier and refuse repeats.

    Args:
        rows: Rows to index.
        key: Attribute holding the identifier.
        label: Table name for error messages.

    Returns:
        Rows keyed by identifier.

    Raises:
        ReconciliationError: If an identifier repeats.
    """
    indexed: dict[str, object] = {}
    for row in rows:
        identifier = str(getattr(row, key))
        if identifier in indexed:
            raise ReconciliationError(f"{label}: duplicate {key} {identifier!r}")
        indexed[identifier] = row
    return indexed


def reconcile(tables: EpisodeTables) -> Mapping[str, int]:
    """Check that the episode's tables agree, and count the rows each table holds.

    Args:
        tables: Rows of one episode.

    Returns:
        Row counts per table.

    Raises:
        ReconciliationError: On any inconsistency; the message names the first one found.
    """
    decisions = _unique(tables.decisions, "decision_id", "decisions")
    orders = _unique(tables.orders, "order_id", "orders")
    fills = _unique(tables.fills, "fill_id", "fills")
    _unique(tables.risk, "risk_id", "risk")
    _unique(tables.exits, "exit_id", "exits")
    for order in tables.orders:
        if order.decision_id not in decisions:
            raise ReconciliationError(
                f"order {order.order_id} follows unknown decision {order.decision_id}"
            )
        if (
            order.side not in ORDER_SIDES
            or not order.quantity > 0
            or not math.isfinite(order.quantity)
        ):
            raise ReconciliationError(f"order {order.order_id} has an invalid side or quantity")
    filled: dict[str, float] = {}
    for fill in tables.fills:
        if fill.order_id not in orders:
            raise ReconciliationError(f"fill {fill.fill_id} follows unknown order {fill.order_id}")
        if not (
            math.isfinite(fill.quantity)
            and fill.quantity > 0
            and math.isfinite(fill.price)
            and fill.price > 0
        ):
            raise ReconciliationError(f"fill {fill.fill_id} has a non-positive or non-finite value")
        filled[fill.order_id] = filled.get(fill.order_id, 0.0) + fill.quantity
    for order_id, total in filled.items():
        ordered = float(orders[order_id].quantity)  # type: ignore[attr-defined]
        if total > ordered + 1e-12:
            raise ReconciliationError(
                f"order {order_id}: fills total {total} exceed ordered {ordered}"
            )
    for exit_row in tables.exits:
        if exit_row.fill_id not in fills:
            raise ReconciliationError(
                f"exit {exit_row.exit_id} closes unknown fill {exit_row.fill_id}"
            )
        if exit_row.reason not in EXIT_REASONS:
            raise ReconciliationError(
                f"exit {exit_row.exit_id} has unknown reason {exit_row.reason!r}"
            )
    for risk in tables.risk:
        if not (math.isfinite(risk.value) and math.isfinite(risk.limit)):
            raise ReconciliationError(f"risk {risk.risk_id} has a non-finite value or limit")
        expected = risk.value >= risk.limit if risk.inclusive else risk.value > risk.limit
        if risk.breached != expected:
            raise ReconciliationError(
                f"risk {risk.risk_id}: breached flag disagrees with value and limit"
            )
    return {
        "decisions": len(tables.decisions),
        "orders": len(tables.orders),
        "fills": len(tables.fills),
        "risk": len(tables.risk),
        "exits": len(tables.exits),
    }


__all__ = [
    "EXIT_REASONS",
    "DecisionRow",
    "EpisodeTables",
    "ExitRow",
    "FillRow",
    "OrderRow",
    "ReconciliationError",
    "RiskRow",
    "reconcile",
]
