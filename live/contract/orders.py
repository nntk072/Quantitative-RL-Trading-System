"""Broker order state, with independent execution identity and status ordering."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from live.contract.value_objects import LEGACY_SCOPE, Execution, OrderIntent, Side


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
    UNKNOWN = "unknown"
    PENDING_CANCEL = "pending_cancel"


TERMINAL = frozenset(
    {OrderState.FILLED, OrderState.REJECTED, OrderState.CANCELED, OrderState.EXPIRED}
)
_BROKER_COMPLETIONS = TERMINAL - {OrderState.FILLED}
_ACTIVE_RESULTS = frozenset({OrderState.ACKED, OrderState.PARTIALLY_FILLED, OrderState.FILLED})
_UNCERTAIN = frozenset({OrderState.UNKNOWN, OrderState.PENDING_CANCEL})
_ALLOWED: dict[OrderState, frozenset[OrderState]] = {
    OrderState.INTENT: frozenset({OrderState.SENT, OrderState.REJECTED}),
    OrderState.SENT: _BROKER_COMPLETIONS | _ACTIVE_RESULTS | _UNCERTAIN,
    OrderState.ACKED: _BROKER_COMPLETIONS | _ACTIVE_RESULTS | _UNCERTAIN,
    OrderState.PARTIALLY_FILLED: (
        (_BROKER_COMPLETIONS - {OrderState.REJECTED})
        | (_ACTIVE_RESULTS - {OrderState.ACKED})
        | _UNCERTAIN
    ),
    OrderState.UNKNOWN: _BROKER_COMPLETIONS | _ACTIVE_RESULTS | _UNCERTAIN,
    OrderState.PENDING_CANCEL: _BROKER_COMPLETIONS | _ACTIVE_RESULTS | _UNCERTAIN,
    OrderState.FILLED: frozenset(),
    OrderState.REJECTED: frozenset(),
    OrderState.CANCELED: frozenset(),
    OrderState.EXPIRED: frozenset(),
}

REPORT_STATES = {
    "accepted": OrderState.ACKED,
    "partially_filled": OrderState.PARTIALLY_FILLED,
    "filled": OrderState.FILLED,
    "rejected": OrderState.REJECTED,
    "canceled": OrderState.CANCELED,
    "expired": OrderState.EXPIRED,
}


class OrderError(ValueError):
    """An order transition or report that the contract refuses."""


@dataclass(slots=True)
class OrderRecord:
    """Track one order's broker status and locally applied executions.

    Attributes:
        intent: Immutable request whose identity and quantity constrain this record.
        state: Current lifecycle state; only transitions in the contract are accepted.
        broker_order_id: Broker-assigned identity once known, or ``None`` beforehand.
        filled_lots: Sum of unique accepted executions, bounded by requested lots.
        executions: Execution identifiers already applied, used for idempotency.
        last_sequence: Greatest execution or status sequence observed.
        reason: Reason text from the most recently accepted broker status.
        sequence_epoch: Epoch of the most recently accepted broker status cursor.
        status_sequence: Sequence within ``sequence_epoch`` of the latest status.
    """

    intent: OrderIntent
    state: OrderState = OrderState.INTENT
    broker_order_id: str | None = None
    filled_lots: int = 0
    executions: set[str] = field(default_factory=set)
    last_sequence: int = -1
    reason: str = ""
    sequence_epoch: int = 0
    status_sequence: int = -1

    @property
    def remaining_lots(self) -> int:
        """Return the unfilled requested quantity in lots.

        Returns:
            Requested lots minus the quantity of unique accepted executions.
        """
        return self.intent.lots - self.filled_lots

    def transition(self, target: OrderState) -> None:
        """Move to a permitted lifecycle state.

        Args:
            target: State to enter under the order transition table.

        Raises:
            OrderError: If the transition is not permitted from the current state.
        """
        if target not in _ALLOWED[self.state]:
            raise OrderError(f"{self.intent.client_order_id}: {self.state} -> {target} refused")
        self.state = target

    def validate_execution(self, execution: Execution) -> None:
        """Validate fill identity, scope, quantity, price representation, and cursor.

        Args:
            execution: Broker execution to check against this order's intent and identity.

        Raises:
            OrderError: If the execution conflicts with the order or has invalid fields.
        """
        if execution.scope != self.intent.scope:
            raise OrderError("fill account or venue differs from the order")
        if execution.symbol != self.intent.symbol and (
            execution.symbol is not None or self.intent.scope != LEGACY_SCOPE
        ):
            raise OrderError("fill instrument differs from the order")
        if execution.client_order_id not in (None, self.intent.client_order_id):
            raise OrderError("fill client order identifier differs from the order")
        if not execution.broker_order_id or self.broker_order_id not in (
            None,
            execution.broker_order_id,
        ):
            raise OrderError("fill broker order identifier differs from the order")
        if not isinstance(execution.side, Side) or execution.side is not self.intent.side:
            raise OrderError("fill side differs from the order side")
        if not execution.execution_id or type(execution.lots) is not int or execution.lots <= 0:
            raise OrderError("fill has an invalid execution identifier or quantity")
        if type(execution.price_ticks) is not int:
            raise OrderError("fill price must be an integer number of ticks")
        if any(
            type(value) is not int or value < 0
            for value in (
                execution.source_ns,
                execution.receive_ns,
                execution.sequence,
                execution.epoch,
            )
        ):
            raise OrderError("fill timestamps and sequence cursor must be nonnegative integers")

    def apply_execution(self, execution: Execution) -> bool:
        """Apply a unique fill without advancing the broker status cursor.

        Args:
            execution: Fill to validate and apply.

        Returns:
            ``True`` if newly applied, or ``False`` for a duplicate execution identifier.

        Raises:
            OrderError: If the fill is invalid, follows an intent or rejection, or overfills.
        """
        self.validate_execution(execution)
        if execution.execution_id in self.executions:
            return False
        if self.state in {OrderState.INTENT, OrderState.REJECTED}:
            raise OrderError(f"{self.intent.client_order_id}: fill after {self.state}")
        if execution.lots > self.remaining_lots:
            raise OrderError(f"{self.intent.client_order_id}: fill would overfill the order")
        filled_lots = self.filled_lots + execution.lots
        if self.state not in {OrderState.CANCELED, OrderState.EXPIRED}:
            if filled_lots == self.intent.lots:
                self.transition(OrderState.FILLED)
            elif self.state not in _UNCERTAIN:
                self.transition(OrderState.PARTIALLY_FILLED)
        self.executions.add(execution.execution_id)
        self.filled_lots = filled_lots
        self.last_sequence = max(self.last_sequence, execution.sequence)
        return True

    def apply_status(
        self, status: OrderState, sequence: int, reason: str = "", *, epoch: int = 0
    ) -> bool:
        """Apply a newer broker status, ignoring stale cursors and flagging terminal conflicts.

        Status cursors compare lexicographically as ``(epoch, sequence)``. A filled
        status requires all requested executions to have already been applied.

        Args:
            status: Broker-reported lifecycle state.
            sequence: Nonnegative status sequence within ``epoch``.
            reason: Broker-provided explanation stored with an accepted status.
            epoch: Nonnegative cursor generation, allowing sequence resets.

        Returns:
            ``True`` if accepted, or ``False`` if stale or a duplicate terminal status.

        Raises:
            OrderError: If the cursor is invalid, the report contradicts applied fills,
                or the resulting lifecycle transition is not permitted.
        """
        if type(epoch) is not int or type(sequence) is not int or epoch < 0 or sequence < 0:
            raise OrderError("broker status cursor must be nonnegative")
        cursor = (epoch, sequence)
        if cursor <= (self.sequence_epoch, self.status_sequence):
            return False
        if self.state in TERMINAL:
            if status is not self.state:
                raise OrderError("newer broker status contradicts terminal order state")
            return False
        if status is OrderState.REJECTED and self.filled_lots:
            raise OrderError("rejected status contradicts executions already applied")
        if status is OrderState.FILLED and self.remaining_lots:
            raise OrderError("filled status lacks the corresponding executions")
        if status is OrderState.PARTIALLY_FILLED and not 0 < self.filled_lots < self.intent.lots:
            raise OrderError("partially filled status lacks the corresponding executions")
        if not (
            (
                status is OrderState.ACKED
                and self.state in {OrderState.PARTIALLY_FILLED, OrderState.PENDING_CANCEL}
            )
            or (status is OrderState.PARTIALLY_FILLED and self.state is OrderState.PENDING_CANCEL)
        ):
            resolved_status = (
                OrderState.PARTIALLY_FILLED
                if status is OrderState.ACKED and self.filled_lots
                else status
            )
            self.transition(resolved_status)
        self.sequence_epoch = epoch
        self.status_sequence = sequence
        self.last_sequence = max(self.last_sequence, sequence)
        self.reason = reason
        return True


OcoChildRole = Literal["target", "stop"]


@dataclass(slots=True)
class OcoChildLifecycle:
    """Reconcile acknowledged target and stop children for one filled position.

    Each child is an ordinary ``OrderRecord``. The group only adds the shared
    remaining-position quantity and deterministic cancel/replace coordination;
    executions, including late fills after cancel acknowledgement, still pass
    through the existing single-order contract.
    """

    group_id: str
    filled_position_lots: int
    remaining_position_lots: int
    children: dict[str, OrderRecord]
    child_roles: dict[str, OcoChildRole]
    active_child_ids: dict[OcoChildRole, str]
    desired_lots_by_child: dict[str, int] = field(default_factory=dict)
    replacement_lots_by_role: dict[OcoChildRole, int] = field(default_factory=dict)
    _execution_ids: set[str] = field(default_factory=set)
    _event_cursor: tuple[int, int] = (0, -1)

    @classmethod
    def from_filled_position(
        cls,
        group_id: str,
        filled_position_lots: int,
        target: OrderRecord,
        stop: OrderRecord,
    ) -> OcoChildLifecycle:
        """Bind acknowledged protective children to the exact filled position.

        Args:
            group_id: Parent position or entry-order identity shared by both children.
            filled_position_lots: Actual filled entry quantity, not the requested quantity.
            target: Acknowledged target child created for the actual filled quantity.
            stop: Acknowledged stop child created for the actual filled quantity.

        Returns:
            A lifecycle group with both child orders registered as active.

        Raises:
            OrderError: If the fill quantity, child identity, scope, side, or state
                does not describe one complete protective pair.
        """
        if (
            not isinstance(group_id, str)
            or not group_id.strip()
            or type(filled_position_lots) is not int
            or filled_position_lots <= 0
        ):
            raise OrderError("OCO group requires a position identity and positive filled quantity")
        orders = {target.intent.client_order_id: target, stop.intent.client_order_id: stop}
        if len(orders) != 2 or any(
            not isinstance(child_id, str) or not child_id.strip() for child_id in orders
        ):
            raise OrderError("OCO target and stop require distinct child identifiers")
        if target.state is not OrderState.ACKED or stop.state is not OrderState.ACKED:
            raise OrderError("OCO children must be acknowledged before activation")
        if any(
            type(order.intent.lots) is not int
            or order.intent.lots != filled_position_lots
            or order.filled_lots != 0
            or order.executions
            or not order.broker_order_id
            or not order.intent.protective
            or order.intent.parent_order_id != group_id
            or order.intent.scope != target.intent.scope
            or order.intent.symbol != target.intent.symbol
            or order.intent.side is not target.intent.side
            for order in orders.values()
        ):
            raise OrderError("OCO children must match the actual fill, parent, scope and exit side")
        return cls(
            group_id=group_id,
            filled_position_lots=filled_position_lots,
            remaining_position_lots=filled_position_lots,
            children=orders,
            child_roles={
                target.intent.client_order_id: "target",
                stop.intent.client_order_id: "stop",
            },
            active_child_ids={
                "target": target.intent.client_order_id,
                "stop": stop.intent.client_order_id,
            },
            desired_lots_by_child={
                target.intent.client_order_id: filled_position_lots,
                stop.intent.client_order_id: filled_position_lots,
            },
        )

    @property
    def pending_cancel_child_ids(self) -> tuple[str, ...]:
        """Return active children whose quantity now needs cancel/replace.

        Returns:
            Active child IDs in role order whose cancel acknowledgement is pending.
        """
        return tuple(
            child_id
            for child_id in self.active_child_ids.values()
            if self.children[child_id].state is OrderState.PENDING_CANCEL
        )

    def record_fill(self, execution: Execution) -> bool:
        """Apply one child execution and request sibling resizing when needed.

        Group cursors impose a stable cross-child event order. A fill reported
        after cancel acknowledgement remains valid when its event cursor is
        newer; ``OrderRecord`` applies it without reopening the canceled order.

        Args:
            execution: Exact broker execution for one registered OCO child.

        Returns:
            Whether the execution was newly applied; duplicates and stale events
            return ``False``.

        Raises:
            OrderError: If the child is unknown or its fill exceeds either its
                own remaining quantity or the open position quantity.
        """
        if execution.execution_id in self._execution_ids:
            return False
        cursor = (execution.epoch, execution.sequence)
        if cursor <= self._event_cursor:
            return False
        child_id = execution.client_order_id
        if not child_id or child_id not in self.children:
            raise OrderError("OCO fill does not identify a registered child")
        child = self.children[child_id]
        child.validate_execution(execution)
        if execution.lots > min(child.remaining_lots, self.remaining_position_lots):
            raise OrderError("OCO child fill exceeds its order or remaining position quantity")
        if not child.apply_execution(execution):
            return False
        self._execution_ids.add(execution.execution_id)
        self.remaining_position_lots -= execution.lots
        self._event_cursor = cursor
        self._reconcile_active_children(cursor)
        return True

    def acknowledge_cancel(self, child_id: str, *, epoch: int, sequence: int) -> bool:
        """Apply a newer cancel acknowledgement and retain the replacement size.

        The canceled child remains in ``children`` so a later execution can be
        reconciled. The current position quantity becomes the required size for
        a replacement after any racing late fill.

        Args:
            child_id: Child order whose pending cancel was acknowledged.
            epoch: Broker event-stream epoch.
            sequence: Broker event sequence within the epoch.

        Returns:
            Whether a newer cancel acknowledgement was accepted.

        Raises:
            OrderError: If the event cursor is malformed.
        """
        if type(epoch) is not int or type(sequence) is not int or epoch < 0 or sequence < 0:
            raise OrderError("OCO event cursor must be nonnegative")
        cursor = (epoch, sequence)
        if cursor <= self._event_cursor:
            return False
        child = self.children.get(child_id)
        if child is None or child.state is not OrderState.PENDING_CANCEL:
            return False
        if not child.apply_status(OrderState.CANCELED, sequence, epoch=epoch):
            return False
        self._event_cursor = cursor
        role = self.child_roles[child_id]
        if self.active_child_ids.get(role) == child_id:
            del self.active_child_ids[role]
        desired_lots = self.remaining_position_lots
        self.desired_lots_by_child[child_id] = desired_lots
        if desired_lots:
            self.replacement_lots_by_role[role] = desired_lots
        else:
            self.replacement_lots_by_role.pop(role, None)
        return True

    def register_replacement(self, role: OcoChildRole, order: OrderRecord) -> None:
        """Register an acknowledged replacement at the latest residual quantity.

        Args:
            role: Protective target or stop role being replaced.
            order: Acknowledged child order with exactly the current residual size.

        Raises:
            OrderError: If no replacement is due or the new child differs in scope,
                parent, side, instrument, or quantity.
        """
        desired_lots = self.replacement_lots_by_role.get(role)
        if desired_lots is None or desired_lots <= 0:
            raise OrderError("OCO replacement is not required for this child role")
        intent = order.intent
        reference = next(iter(self.children.values())).intent
        if (
            order.state is not OrderState.ACKED
            or not order.broker_order_id
            or order.filled_lots != 0
            or intent.client_order_id in self.children
            or intent.lots != desired_lots
            or not intent.protective
            or intent.parent_order_id != self.group_id
            or intent.scope != reference.scope
            or intent.symbol != reference.symbol
            or intent.side is not reference.side
        ):
            raise OrderError("OCO replacement must match the latest acknowledged residual size")
        if role in self.active_child_ids:
            raise OrderError("OCO role already has an active child")
        self.children[intent.client_order_id] = order
        self.child_roles[intent.client_order_id] = role
        self.active_child_ids[role] = intent.client_order_id
        self.desired_lots_by_child[intent.client_order_id] = desired_lots
        del self.replacement_lots_by_role[role]

    def _reconcile_active_children(self, cursor: tuple[int, int]) -> None:
        """Mark live children for cancel/replace when their size exceeds exposure.

        Args:
            cursor: Accepted group event epoch and sequence used for the pending-cancel transition.
        """
        for role, child_id in tuple(self.active_child_ids.items()):
            child = self.children[child_id]
            desired_lots = self.remaining_position_lots
            self.desired_lots_by_child[child_id] = desired_lots
            if child.remaining_lots == desired_lots:
                continue
            if child.state in {OrderState.ACKED, OrderState.PARTIALLY_FILLED}:
                child.apply_status(
                    OrderState.PENDING_CANCEL,
                    cursor[1],
                    "oco_sibling_quantity_changed",
                    epoch=cursor[0],
                )
            elif child.state is OrderState.PENDING_CANCEL:
                continue
            elif child.state in {OrderState.CANCELED, OrderState.EXPIRED, OrderState.REJECTED}:
                if self.active_child_ids.get(role) == child_id:
                    del self.active_child_ids[role]
                if desired_lots:
                    self.replacement_lots_by_role[role] = desired_lots
                else:
                    self.replacement_lots_by_role.pop(role, None)
        for role in self.replacement_lots_by_role:
            self.replacement_lots_by_role[role] = self.remaining_position_lots
        if self.remaining_position_lots == 0:
            self.replacement_lots_by_role.clear()
