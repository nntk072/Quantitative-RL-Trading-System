"""Reconciliation against the broker, which is the source of truth.

The local ledger never invents a fill. ``reconcile`` compares the net lots the runtime derived from
applied executions with the broker's positions. Any difference is a mismatch, and the runtime halts
on it. Executions the broker reports for an order the runtime does not know are reported as orphans
and are not applied to any position until an operator reviews them.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from live.contract.orders import REPORT_STATES, TERMINAL, OrderRecord, OrderState
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    PositionSnapshot,
)


class SnapshotPart(StrEnum):
    """Independently completed parts of one broker reconciliation request."""

    OPEN_ORDERS = "open_orders"
    COMPLETED_ORDERS = "completed_orders"
    EXECUTIONS = "executions"
    ACCOUNT = "account"
    POSITIONS = "positions"


@dataclass(frozen=True, slots=True)
class BrokerSnapshot:
    """Hold account-scoped broker evidence and its declared history coverage.

    Attributes:
        request_id: Broker request identity; must be nonempty for valid coverage.
        scope: Account and venue to which every returned row must belong.
        history_from_ns: Inclusive beginning of the requested execution history, in ns.
        as_of_ns: Snapshot time and inclusive end of the declared history window, in ns.
        complete: Snapshot components the broker explicitly marked complete.
        account: Account evidence for ``scope``, when returned.
        positions: Position rows, with at most one row per symbol.
        open_orders: Nonterminal order reports included in the snapshot.
        completed_orders: Terminal order reports included in the snapshot.
        executions: Execution reports within the declared history window.
        protection_verified: Whether broker-side protective orders were verified.
        execution_final_through_ns: Optional watermark declaring execution history final.
    """

    request_id: str
    scope: BrokerScope
    history_from_ns: int
    as_of_ns: int
    complete: frozenset[SnapshotPart]
    account: AccountSnapshot | None = None
    positions: tuple[PositionSnapshot, ...] = ()
    open_orders: tuple[BrokerOrderReport, ...] = ()
    completed_orders: tuple[BrokerOrderReport, ...] = ()
    executions: tuple[Execution, ...] = ()
    protection_verified: bool = False
    execution_final_through_ns: int | None = None

    def coverage_errors(self, scope: BrokerScope, required_from_ns: int) -> list[str]:
        """List incomplete, mismatched, or out-of-window snapshot evidence.

        Args:
            scope: Expected account and venue for this reconciliation.
            required_from_ns: Earliest execution-history timestamp required, in ns.

        Returns:
            Error codes in deterministic order for missing components and invalid evidence.
        """
        errors: list[str] = []
        complete_valid = isinstance(self.complete, frozenset) and all(
            isinstance(part, SnapshotPart) for part in self.complete
        )
        if not complete_valid:
            errors.append("complete_malformed")
        else:
            errors.extend(sorted(part.value for part in set(SnapshotPart) - self.complete))
        if (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
            or not isinstance(self.scope, BrokerScope)
            or self.scope != scope
        ):
            errors.append("request_scope")

        window_valid = (
            type(self.history_from_ns) is int
            and type(self.as_of_ns) is int
            and type(required_from_ns) is int
        )
        if not window_valid or not (0 <= self.history_from_ns <= required_from_ns <= self.as_of_ns):
            errors.append("history_window")
        if type(self.protection_verified) is not bool:
            errors.append("protection_status")

        if not isinstance(self.account, AccountSnapshot) or self.account.scope != scope:
            errors.append("account_scope")
        elif (
            type(self.account.source_ns) is not int
            or self.account.source_ns < 0
            or type(self.account.receive_ns) is not int
            or self.account.receive_ns < 0
            or not window_valid
            or self.account.source_ns > self.as_of_ns
        ):
            errors.append("account_source_time")

        row_groups: tuple[tuple[object, type[Any], str, str], ...] = (
            (self.positions, PositionSnapshot, "position_rows", "position_scope"),
            (self.open_orders, BrokerOrderReport, "open_order_rows", "open_order_scope"),
            (
                self.completed_orders,
                BrokerOrderReport,
                "completed_order_rows",
                "completed_order_scope",
            ),
            (self.executions, Execution, "execution_rows", "execution_scope"),
        )
        safe_groups: list[tuple[tuple[Any, ...], str]] = []
        for rows, row_type, malformed_reason, scope_reason in row_groups:
            if not isinstance(rows, tuple) or any(not isinstance(row, row_type) for row in rows):
                errors.append(malformed_reason)
                safe_groups.append(((), scope_reason))
            else:
                safe_groups.append((rows, scope_reason))
                if any(row.scope != scope for row in rows):
                    errors.append(scope_reason)

        positions = safe_groups[0][0]
        open_orders = safe_groups[1][0]
        completed_orders = safe_groups[2][0]
        executions = safe_groups[3][0]
        invalid_position = any(
            not isinstance(row.symbol, str)
            or not row.symbol.strip()
            or type(row.net_lots) is not int
            or type(row.source_ns) is not int
            or row.source_ns < 0
            or type(row.receive_ns) is not int
            or row.receive_ns < 0
            for row in positions
        )
        if invalid_position:
            errors.append("position_row_integrity")
        elif len({row.symbol for row in positions}) != len(positions):
            errors.append("duplicate_position")
        if (
            window_valid
            and any(
                type(row.source_ns) is int and row.source_ns > self.as_of_ns for row in positions
            )
            or not window_valid
            and positions
        ):
            errors.append("position_source_time")
        if (
            window_valid
            and any(
                type(row.source_ns) is not int or row.source_ns < 0 or row.source_ns > self.as_of_ns
                for row in (*open_orders, *completed_orders)
            )
            or not window_valid
            and (open_orders or completed_orders)
        ):
            errors.append("order_source_time")
        if any(
            type(row.receive_ns) is not int or row.receive_ns < 0
            for row in (*open_orders, *completed_orders)
        ):
            errors.append("order_source_time")
        if (
            window_valid
            and any(
                type(row.source_ns) is not int
                or row.source_ns < self.history_from_ns
                or row.source_ns > self.as_of_ns
                for row in executions
            )
            or not window_valid
            and executions
        ):
            errors.append("execution_window")
        if any(type(row.receive_ns) is not int or row.receive_ns < 0 for row in executions):
            errors.append("execution_source_time")

        finality_valid = self.execution_final_through_ns is None or (
            type(self.execution_final_through_ns) is int and self.execution_final_through_ns >= 0
        )
        if not finality_valid or (
            self.execution_final_through_ns is not None
            and window_valid
            and self.execution_final_through_ns < self.history_from_ns
        ):
            errors.append("execution_finality_watermark")
        statuses = (*open_orders, *completed_orders)
        if any(
            not isinstance(row.client_order_id, str)
            or not row.client_order_id
            or not isinstance(row.broker_order_id, str)
            or not row.broker_order_id
            for row in statuses
        ):
            errors.append("order_identity_or_quantity")
        else:
            if len({row.client_order_id for row in statuses}) != len(statuses) or len(
                {row.broker_order_id for row in statuses}
            ) != len(statuses):
                errors.append("duplicate_order_identity")
        if any(type(row.filled_lots) is not int or row.filled_lots < 0 for row in statuses):
            errors.append("order_identity_or_quantity")
        if any(
            not isinstance(row.status, str)
            or REPORT_STATES.get(row.status) in TERMINAL
            or row.status not in REPORT_STATES
            for row in open_orders
        ) or any(
            not isinstance(row.status, str) or REPORT_STATES.get(row.status) not in TERMINAL
            for row in completed_orders
        ):
            errors.append("order_snapshot_status")
        if any(row.status in {"canceled", "expired"} for row in completed_orders) and (
            self.execution_final_through_ns is None
            or not finality_valid
            or not window_valid
            or self.execution_final_through_ns < self.as_of_ns
        ):
            errors.append("execution_finality")
        return errors


@dataclass(frozen=True, slots=True)
class PositionMismatch:
    """Record one symbol whose local and broker net lot counts differ.

    Attributes:
        symbol: Instrument identifier for the mismatching position.
        local_lots: Signed net quantity derived from locally applied executions.
        broker_lots: Signed net quantity reported by the broker.
    """

    symbol: str
    local_lots: int
    broker_lots: int


@dataclass(slots=True)
class ReconciliationReport:
    """Result of one reconciliation pass.

    Attributes:
        mismatches: Symbols whose positions differ.
        orphan_execution_ids: Broker fills for orders the runtime does not know.
    """

    mismatches: list[PositionMismatch] = field(default_factory=list)
    orphan_execution_ids: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    order_issues: list[str] = field(default_factory=list)
    protection_verified: bool = True

    @property
    def clean(self) -> bool:
        """Report whether reconciliation found no unresolved issue.

        Returns:
            ``True`` only when protection is verified and mismatch, orphan, incomplete,
            and order-issue lists are all empty.
        """
        return self.protection_verified and not (
            self.mismatches or self.orphan_execution_ids or self.incomplete or self.order_issues
        )


def reconcile(
    local_net_lots: dict[str, int],
    broker_positions: list[PositionSnapshot],
    orphan_execution_ids: list[str],
) -> ReconciliationReport:
    """Compare local and broker positions and report every difference.

    Symbols missing from either side are treated as having zero net lots. Orphan
    execution identifiers are sorted and preserved in the report; no fills are applied.

    Args:
        local_net_lots: Signed lots per symbol, derived from applied executions only.
        broker_positions: Broker position snapshots, one per symbol.
        orphan_execution_ids: Fill identifiers the runtime could not attribute to an order.

    Returns:
        The report, with position mismatches ordered by symbol.
    """
    broker = {position.symbol: position.net_lots for position in broker_positions}
    report = ReconciliationReport(orphan_execution_ids=sorted(orphan_execution_ids))
    for symbol in sorted(set(local_net_lots) | set(broker)):
        local = local_net_lots.get(symbol, 0)
        remote = broker.get(symbol, 0)
        if local != remote:
            report.mismatches.append(PositionMismatch(symbol, local, remote))
    return report


def reconcile_snapshot(
    snapshot: BrokerSnapshot,
    scope: BrokerScope,
    orders: Mapping[str, OrderRecord],
    local_net_lots: dict[str, int],
    execution_ids: Set[str],
) -> ReconciliationReport:
    """Check a broker snapshot against locally routed orders and applied executions.

    Incomplete or invalid coverage returns immediately without comparing positions.
    Unrecognized broker orders and executions are reported for review; they are not
    applied to local state.

    Args:
        snapshot: Account-scoped broker evidence to validate.
        scope: Required account and venue.
        orders: Local orders keyed by client order identifier.
        local_net_lots: Signed locally derived net lots per symbol.
        execution_ids: Execution identifiers already applied locally.

    Returns:
        A report containing coverage, position, execution, protection, and order issues.
    """
    routed = {
        client_id: order
        for client_id, order in orders.items()
        if order.state is not OrderState.INTENT
    }
    required_from_ns = min(
        (order.intent.created_ns for order in routed.values()), default=snapshot.as_of_ns
    )
    incomplete = snapshot.coverage_errors(scope, required_from_ns)
    if incomplete:
        return ReconciliationReport(
            incomplete=incomplete, protection_verified=snapshot.protection_verified
        )

    remote_exec_ids = {row.execution_id for row in snapshot.executions}
    result = reconcile(
        local_net_lots, list(snapshot.positions), list(remote_exec_ids - execution_ids)
    )
    result.protection_verified = snapshot.protection_verified
    if execution_ids - remote_exec_ids:
        result.incomplete.append("local_executions_missing")
    seen: set[str] = set()
    broker_ids: set[str] = set()
    for rows, completed in ((snapshot.open_orders, False), (snapshot.completed_orders, True)):
        for row in rows:
            client_id = row.client_order_id
            local = routed.get(client_id)
            if client_id in seen or row.broker_order_id in broker_ids:
                result.order_issues.append(f"duplicate_order:{client_id}")
            seen.add(client_id)
            broker_ids.add(row.broker_order_id)
            if local is None:
                result.order_issues.append(f"external_order:{client_id}")
            elif not _matches_order(local, row, completed=completed):
                result.order_issues.append(f"order_mismatch:{client_id}")
    result.order_issues.extend(
        f"missing_order:{client_id}" for client_id in sorted(routed.keys() - seen)
    )
    return result


def _matches_order(order: OrderRecord, row: BrokerOrderReport, *, completed: bool) -> bool:
    """Check whether a broker report agrees with the local order projection.

    Args:
        order: Locally tracked order.
        row: Broker's order status and cumulative filled quantity.
        completed: Whether the report came from the completed-orders collection.

    Returns:
        ``True`` when status category, broker identifier, and filled lots agree.
    """
    remote_state = REPORT_STATES.get(row.status)
    if remote_state is None or (remote_state in TERMINAL) != completed:
        return False
    if remote_state is OrderState.ACKED and row.filled_lots:
        remote_state = OrderState.PARTIALLY_FILLED
    return (
        order.state is remote_state
        and order.broker_order_id == row.broker_order_id
        and order.filled_lots == row.filled_lots
    )
