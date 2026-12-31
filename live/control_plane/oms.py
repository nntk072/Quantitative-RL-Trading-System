"""PostgreSQL order lifecycle over the existing lease, intent, fill and outbox tables.

Each database operation owns a dedicated, idle connection transaction. The lease row
serializes writes and prevents a concurrent lease takeover during dispatch. A committed
submission marker survives loss of the dispatch transaction and is never reused for
another send. Broker credentials still require a single active owner across failover.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal

from live.contract.broker import BrokerError
from live.contract.event_log import payload_hash
from live.contract.orders import REPORT_STATES, TERMINAL, OrderError, OrderRecord, OrderState
from live.contract.reconcile import BrokerSnapshot, ReconciliationReport, reconcile_snapshot
from live.contract.value_objects import (
    LEGACY_SCOPE,
    BrokerOrderReport,
    BrokerScope,
    CfdAdmissionBinding,
    Execution,
    FuturesAdmissionBinding,
    OrderIntent,
    Side,
)
from live.control_plane.repository import Lease, LeaseStore, Outbox

Operation = Literal["submit", "cancel"]


class RiskReservationLimitError(OrderError):
    """The proposed reservation would exceed the account's total-risk cap."""


@dataclass(frozen=True, slots=True)
class DispatchResult:
    """Return the durable order state observed after a dispatch attempt.

    Attributes:
        state: Current durable lifecycle state, including ``UNKNOWN`` when the
            broker outcome cannot be established.
        broker_order_id: Broker identifier bound to the order, if one is known.
    """

    state: OrderState
    broker_order_id: str | None


class DurableOMS:
    """Serialize scoped order, risk, fill, and reconciliation changes.

    Each operation uses the dedicated idle connection and validates the account
    fencing lease before committing its event and outbox records.
    """

    def __init__(self, connection: Any, scope: BrokerScope, lease: Lease) -> None:
        """Bind one idle PostgreSQL connection to an explicitly scoped lease.

        Args:
            connection: Dedicated non-autocommit PostgreSQL connection with no
                open transaction.
            scope: Explicit venue and account identity owned by ``lease``.
            lease: Current fencing lease for the account-wide OMS.

        Raises:
            ValueError: If ``scope`` is legacy or ``lease`` names another scope.
        """
        if scope == LEGACY_SCOPE or lease.lease_name != self.lease_name(scope):
            raise ValueError("durable OMS requires a lease bound to an explicit broker scope")
        self._conn = connection
        self.scope = scope
        self._key = (scope.venue, scope.account_id)
        self._lease = lease

    @staticmethod
    def lease_name(scope: BrokerScope) -> str:
        """Return the account-wide lease name shared by every run and strategy.

        Args:
            scope: Venue and account whose order state must be serialized.

        Returns:
            Stable compact JSON lease key prefixed with ``oms:``.
        """
        return "oms:" + json.dumps([scope.venue, scope.account_id], separators=(",", ":"))

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        """Run one transaction while holding and validating the fencing lease.

        Yields:
            Database cursor inside the lease-protected transaction.

        Raises:
            RuntimeError: If the connection is autocommit or already in a transaction.
            BaseException: Re-raises any operation failure after rolling back.
        """
        if self._conn.autocommit or self._conn.info.transaction_status.name != "IDLE":
            raise RuntimeError("OMS requires a dedicated, idle non-autocommit connection")
        try:
            with self._conn.cursor() as cursor:
                LeaseStore.lock_for_write(cursor, self._lease)
                yield cursor
            self._conn.commit()
        except BaseException:
            if not self._conn.closed:
                self._conn.rollback()
            raise

    def _event(
        self, cursor: Any, kind: str, payload: dict[str, Any], client_id: str | None = None
    ) -> int:
        """Append a scoped OMS event and its outbox projection atomically.

        Args:
            cursor: Cursor in the active lease-protected transaction.
            kind: Event type projected to the outbox topic.
            payload: JSON-serializable event data.
            client_id: Related local order identity, or ``None`` for account events.

        Returns:
            Database-assigned immutable event ID.

        Raises:
            RuntimeError: If the corresponding outbox event ID already exists.
        """
        cursor.execute(
            "INSERT INTO oms_order_events (venue, account_id, client_order_id, fencing_token, kind, payload)"
            " VALUES (%s, %s, %s, %s, %s, %s) RETURNING event_id",
            (
                *self._key,
                client_id,
                self._lease.fencing_token,
                kind,
                json.dumps(payload, sort_keys=True),
            ),
        )
        event_id = int(cursor.fetchone()[0])
        if not Outbox.enqueue_in_transaction(
            cursor,
            f"oms:{event_id}",
            f"oms.{kind}",
            {
                "event_id": event_id,
                "scope": asdict(self.scope),
                "client_order_id": client_id,
                **payload,
            },
        ):
            raise RuntimeError("OMS outbox event identifier already exists")
        return event_id

    def _latch(
        self, cursor: Any, kind: str, payload: dict[str, Any], client_id: str | None = None
    ) -> None:
        """Persist a blocking risk or integrity latch with its source event.

        Args:
            cursor: Cursor in the active lease-protected transaction.
            kind: Blocking latch category.
            payload: Evidence recorded with the source event.
            client_id: Related local order identity, or ``None`` for account events.

        Returns:
            ``None``; event and latch are written in the caller's transaction.
        """
        event_id = self._event(cursor, kind, payload, client_id)
        cursor.execute(
            "INSERT INTO oms_risk_latches (venue, account_id, kind, source_event_id)"
            " VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (*self._key, kind, event_id),
        )

    def latch_risk(
        self, kind: Literal["daily_loss", "max_loss"], equity_cents: int, floor_cents: int
    ) -> None:
        """Persist a hard risk floor breach and block future dispatch in this account.

        Args:
            kind: Risk floor whose breach must remain latched.
            equity_cents: Observed account equity in integer cents.
            floor_cents: Configured hard floor in integer cents.
        """
        with self._transaction() as cursor:
            self._latch(cursor, kind, {"equity_cents": equity_cents, "floor_cents": floor_cents})

    def record_gate_breach(
        self, kind: Literal["daily_loss", "max_loss"], equity_cents: int
    ) -> None:
        """Persist a hard breach computed by the account risk gate.

        Args:
            kind: Breached daily-loss or maximum-loss floor.
            equity_cents: Account equity reported by the risk gate, in cents.
        """
        with self._transaction() as cursor:
            self._latch(cursor, kind, {"equity_cents": equity_cents, "source": "futures_risk_gate"})

    def _get_order(self, cursor: Any, client_id: str) -> OrderRecord | None:
        """Load one order projection from the current broker account scope.

        Args:
            cursor: Cursor in the active transaction.
            client_id: Local order identity to retrieve.

        Returns:
            Reconstructed order, or ``None`` when no scoped intent matches.
        """
        cursor.execute(
            "SELECT payload, state, broker_order_id, filled_lots, sequence_epoch, status_sequence"
            " FROM intents WHERE venue = %s AND account_id = %s AND client_order_id = %s",
            (*self._key, client_id),
        )
        row = cursor.fetchone()
        return _order_from_row(row) if row is not None else None

    def _save_order(self, cursor: Any, order: OrderRecord) -> None:
        """Persist mutable lifecycle fields for an existing scoped intent.

        Args:
            cursor: Cursor in the active transaction.
            order: Updated order projection to persist.

        Returns:
            ``None``; updates the matching scoped intent row.
        """
        cursor.execute(
            "UPDATE intents SET state = %s, broker_order_id = %s, filled_lots = %s,"
            " sequence_epoch = %s, status_sequence = %s, updated_at = clock_timestamp()"
            " WHERE venue = %s AND account_id = %s AND client_order_id = %s",
            (
                order.state,
                order.broker_order_id,
                order.filled_lots,
                order.sequence_epoch,
                order.status_sequence,
                *self._key,
                order.intent.client_order_id,
            ),
        )

    def record_intent(
        self,
        intent: OrderIntent,
        run_id: str,
        *,
        reserved_risk_cents: int,
        max_total_risk_cents: int,
        admission_binding: FuturesAdmissionBinding | CfdAdmissionBinding | None = None,
    ) -> OrderRecord:
        """Record a risk-admitted intent or return its existing durable state.

        The intent identity is immutable: an exact replay returns the persisted
        order, while a changed payload latches a conflict and raises ``OrderError``.

        Args:
            intent: Scoped order request already admitted by the risk layer.
            run_id: Run identity associated with the durable intent.
            reserved_risk_cents: Non-negative risk reservation in integer cents.
            max_total_risk_cents: Configured account-wide cap, checked under the OMS lease.
            admission_binding: Policy, account-risk, and broker-snapshot identity for account risk.

        Returns:
            Persisted order projection for the intent.

        Raises:
            OrderError: If identity, scope, quantity, or reservation is invalid,
                or the client identity was reused with a different payload.
        """
        if (
            intent.scope != self.scope
            or not intent.strategy_id.strip()
            or intent.strategy_id == "legacy"
            or not intent.client_order_id.strip()
            or not intent.symbol.strip()
            or type(intent.lots) is not int
            or intent.lots <= 0
            or type(reserved_risk_cents) is not int
            or reserved_risk_cents < 0
        ):
            raise OrderError(
                "invalid scope, identity, quantity or risk reservation for a durable intent"
            )
        if admission_binding is not None and not isinstance(
            admission_binding, (FuturesAdmissionBinding, CfdAdmissionBinding)
        ):
            raise OrderError("account admission binding is malformed")
        client_id = intent.client_order_id
        body = asdict(intent)
        identity = {
            "intent": body,
            "run_id": run_id,
            "reserved_risk_cents": reserved_risk_cents,
        }
        if admission_binding is not None:
            identity["admission_binding"] = asdict(admission_binding)
        digest = payload_hash(identity)
        if type(max_total_risk_cents) is not int or max_total_risk_cents <= 0:
            raise OrderError("total risk cap must be a positive integer")
        conflict = False
        with self._transaction() as cursor:
            cursor.execute(
                "SELECT payload_hash, venue, account_id FROM intents WHERE client_order_id = %s",
                (client_id,),
            )
            existing = cursor.fetchone()
            if existing is not None:
                if existing[0] == digest and (existing[1], existing[2]) == self._key:
                    order = self._get_order(cursor, client_id)
                    if order is not None:
                        return order
                self._latch(
                    cursor, "intent_conflict", {"attempted_payload_hash": digest}, client_id
                )
                conflict = True
            else:
                if admission_binding is not None:
                    if isinstance(admission_binding, FuturesAdmissionBinding):
                        self._validate_futures_admission_binding(cursor, admission_binding)
                    else:
                        self._validate_cfd_admission_binding(cursor, admission_binding)
                if (
                    self._outstanding_risk_cents(cursor) + reserved_risk_cents
                    > max_total_risk_cents
                ):
                    raise RiskReservationLimitError("total account risk limit would be exceeded")
                self._record_intent(
                    cursor, intent, run_id, body, digest, reserved_risk_cents, admission_binding
                )
                order = self._get_order(cursor, client_id)
                if order is not None:
                    return order
                # The global client-order primary key is not serialized by the
                # account-scoped lease when two accounts race on the same ID.
                cursor.execute(
                    "SELECT payload_hash, venue, account_id FROM intents"
                    " WHERE client_order_id = %s",
                    (client_id,),
                )
                raced = cursor.fetchone()
                if raced is None:
                    raise RuntimeError("durable intent insert did not produce an order")
                if raced[0] == digest and (raced[1], raced[2]) == self._key:
                    order = self._get_order(cursor, client_id)
                    if order is not None:
                        return order
                self._latch(
                    cursor, "intent_conflict", {"attempted_payload_hash": digest}, client_id
                )
                conflict = True
        if conflict:
            raise OrderError("immutable intent identity reused with a different payload")
        raise RuntimeError("durable intent admission ended without a result")

    def _validate_futures_admission_binding(
        self, cursor: Any, binding: FuturesAdmissionBinding
    ) -> None:
        """Require the binding's broker evidence to remain the latest clean snapshot.

        Args:
            cursor: Cursor in the active lease-protected transaction.
            binding: Immutable risk and broker-snapshot identity being reserved.

        Raises:
            OrderError: If the latest reconciliation is missing, dirty, stale, or mismatched.
        """
        cursor.execute(
            "SELECT r.request_id, r.clean, r.fencing_token,"
            " (r.snapshot->>'as_of_ns')::BIGINT, (r.snapshot->>'valid_until_ns')::BIGINT,"
            " r.snapshot->'account'->'scope'->>'account_id',"
            " (r.snapshot->'account'->>'equity_cents')::BIGINT,"
            " (r.snapshot->'account'->>'source_ns')::BIGINT, r.event_id_watermark,"
            " COALESCE((SELECT MAX(e.event_id) FROM oms_order_events e"
            " WHERE e.venue = r.venue AND e.account_id = r.account_id), 0)"
            " FROM oms_reconciliations r WHERE r.venue = %s AND r.account_id = %s"
            " ORDER BY r.reconciliation_id DESC LIMIT 1 FOR SHARE",
            self._key,
        )
        row = cursor.fetchone()
        if row is None or (
            row[0] != binding.reconciliation_request_id
            or row[1] is not True
            or row[2] != self._lease.fencing_token
            or row[3] != binding.snapshot_as_of_ns
            or row[4] is None
            or row[4] < binding.decision_ns
            or row[5] != self.scope.account_id
            or row[6] != binding.account_equity_cents
            or row[7] != binding.account_observed_at_ns
            or row[8] != binding.risk_state_version
            or row[9] != row[8]
        ):
            raise OrderError("futures admission requires the current clean reconciliation")

    def _validate_cfd_admission_binding(self, cursor: Any, binding: CfdAdmissionBinding) -> None:
        """Require exact CFD policy, account values, and current reconciliation evidence.

        Args:
            cursor: Open transaction cursor holding the account lease.
            binding: Decision-time account and reconciliation identity to verify.
        """
        cursor.execute(
            "SELECT r.request_id, r.clean, r.fencing_token,"
            " (r.snapshot->>'as_of_ns')::BIGINT, (r.snapshot->>'valid_until_ns')::BIGINT,"
            " r.snapshot->'account'->'scope'->>'account_id',"
            " (r.snapshot->'account'->>'balance_cents')::BIGINT,"
            " (r.snapshot->'account'->>'equity_cents')::BIGINT,"
            " (r.snapshot->'account'->>'source_ns')::BIGINT, r.event_id_watermark,"
            " COALESCE((SELECT MAX(e.event_id) FROM oms_order_events e"
            " WHERE e.venue = r.venue AND e.account_id = r.account_id), 0)"
            " FROM oms_reconciliations r WHERE r.venue = %s AND r.account_id = %s"
            " ORDER BY r.reconciliation_id DESC LIMIT 1 FOR SHARE",
            self._key,
        )
        row = cursor.fetchone()
        if row is None or (
            row[0] != binding.reconciliation_request_id
            or row[1] is not True
            or row[2] != self._lease.fencing_token
            or row[3] != binding.snapshot_as_of_ns
            or row[4] is None
            or row[4] < binding.decision_ns
            or row[5] != self.scope.account_id
            or row[6] != binding.account_balance_cents
            or row[7] != binding.account_equity_cents
            or row[8] != binding.account_observed_at_ns
            or row[9] != binding.state_cursor
            or row[10] != row[9]
        ):
            raise OrderError("CFD admission requires the current clean reconciliation")

    def latest_reconciliation_event_watermark(self, request_id: str) -> int | None:
        """Return the current event cursor for one latest clean account snapshot.

        Args:
            request_id: Reconciliation request ID that must still be the latest clean snapshot.

        Returns:
            Current OMS event watermark, or ``None`` if the request or cursor is stale.
        """
        if not isinstance(request_id, str) or not request_id.strip():
            return None
        with self._transaction() as cursor:
            cursor.execute(
                "SELECT r.request_id, r.clean, r.event_id_watermark,"
                " COALESCE((SELECT MAX(e.event_id) FROM oms_order_events e"
                " WHERE e.venue = r.venue AND e.account_id = r.account_id), 0)"
                " FROM oms_reconciliations r WHERE r.venue = %s AND r.account_id = %s"
                " ORDER BY r.reconciliation_id DESC LIMIT 1 FOR SHARE",
                self._key,
            )
            row = cursor.fetchone()
        if row is None or row[0] != request_id or row[1] is not True or row[2] != row[3]:
            return None
        return int(row[2])

    def _record_intent(
        self,
        cursor: Any,
        intent: OrderIntent,
        run_id: str,
        body: dict[str, Any],
        digest: str,
        reserved_risk_cents: int,
        admission_binding: FuturesAdmissionBinding | CfdAdmissionBinding | None,
    ) -> None:
        """Insert the immutable intent, reservation, and corresponding event.

        Args:
            cursor: Cursor in the active transaction.
            intent: Scoped immutable order request.
            run_id: Registered run associated with the order.
            body: JSON-ready intent payload.
            digest: Hash covering the intent, run ID, and reservation.
            reserved_risk_cents: Risk reservation in integer cents.
            admission_binding: Policy and reconciled-account identity, when applicable.

        Returns:
            ``None``; inserts rows and event only when the identity is new.

        Raises:
            OrderError: If a parent or replacement order is absent from this scope.
        """
        client_id = intent.client_order_id
        for linked_id in (intent.parent_order_id, intent.replaces_order_id):
            if linked_id is not None and self._get_order(cursor, linked_id) is None:
                raise OrderError("related order must already exist in the same broker scope")
        cursor.execute(
            "INSERT INTO intents (client_order_id, run_id, symbol, side, kind, lots, limit_ticks, state,"
            " venue, account_id, strategy_id, parent_order_id, replaces_order_id, payload, payload_hash)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, 'intent', %s, %s, %s, %s, %s, %s, %s)"
            " ON CONFLICT DO NOTHING",
            (
                client_id,
                run_id,
                intent.symbol,
                intent.side,
                intent.kind,
                intent.lots,
                intent.limit_ticks,
                *self._key,
                intent.strategy_id,
                intent.parent_order_id,
                intent.replaces_order_id,
                json.dumps(body, sort_keys=True),
                digest,
            ),
        )
        if cursor.rowcount == 1:
            cursor.execute(
                "INSERT INTO oms_reservations (venue, account_id, client_order_id, risk_cents)"
                " VALUES (%s, %s, %s, %s)",
                (*self._key, client_id, reserved_risk_cents),
            )
            event_payload = {"intent": body, "reserved_risk_cents": reserved_risk_cents}
            if admission_binding is not None:
                event_payload["admission_binding"] = asdict(admission_binding)
            self._event(cursor, "intent", event_payload, client_id)

    def outstanding_risk_cents(self) -> int:
        """Return risk held until each order is terminal and cleanly reconciled.

        Returns:
            Sum of reserved integer cents for non-terminal orders and terminal
            cancels/expiries without later clean, execution-final reconciliation.
        """
        with self._transaction() as cursor:
            return self._outstanding_risk_cents(cursor)

    def _outstanding_risk_cents(self, cursor: Any) -> int:
        """Query active reservations inside the caller's lease-protected transaction.

        Args:
            cursor: Cursor in the active transaction.

        Returns:
            Sum of reservations not released by complete, execution-final reconciliation.
        """
        cursor.execute(
            "SELECT COALESCE(SUM(r.risk_cents), 0) FROM oms_reservations r"
            " JOIN intents i USING (venue, account_id, client_order_id)"
            " WHERE r.venue = %s AND r.account_id = %s AND ("
            " i.state NOT IN ('filled', 'rejected', 'canceled', 'expired')"
            " OR (i.state IN ('canceled', 'expired') AND NOT EXISTS ("
            "   SELECT 1 FROM oms_order_events e JOIN oms_reconciliations rec"
            "     ON rec.venue = e.venue AND rec.account_id = e.account_id AND rec.clean"
            "     AND rec.event_id_watermark > e.event_id"
            "     AND (rec.snapshot->>'as_of_ns')::BIGINT >= (e.payload->>'source_ns')::BIGINT"
            "     AND (rec.snapshot->>'execution_final_through_ns')::BIGINT"
            "       >= (rec.snapshot->>'as_of_ns')::BIGINT"
            "     AND NOT EXISTS (SELECT 1 FROM oms_order_events late"
            "       WHERE late.venue = e.venue AND late.account_id = e.account_id"
            "       AND late.client_order_id = e.client_order_id AND late.kind = 'execution'"
            "       AND late.event_id > rec.event_id_watermark)"
            "   WHERE e.venue = i.venue AND e.account_id = i.account_id"
            "     AND e.client_order_id = i.client_order_id AND e.kind = 'order_status'"
            "     AND e.payload->>'status' = i.state"
            " )) )",
            self._key,
        )
        return int(cursor.fetchone()[0])

    def entry_ready(self) -> bool:
        """Check reconciliation and unresolved order state under the active lease.

        Returns:
            ``True`` only when the latest reconciliation is clean, current for
            this fencing token, unexpired, and no blocking latch or unresolved
            order remains.
        """
        with self._transaction() as cursor:
            return self._ready(cursor)

    def _ready(self, cursor: Any, *, marked_client_id: str | None = None) -> bool:
        """Require current clean reconciliation, no latches, and no unknown orders.

        Args:
            cursor: Cursor in the active transaction.
            marked_client_id: Order whose just-committed submit marker may be ignored.

        Returns:
            Whether the account satisfies every durable entry-readiness condition.
        """
        cursor.execute(
            "SELECT 1 FROM oms_risk_latches WHERE venue = %s AND account_id = %s LIMIT 1",
            self._key,
        )
        if cursor.fetchone() is not None:
            return False
        cursor.execute(
            "SELECT r.clean AND r.fencing_token = %s AND"
            " (r.snapshot->>'valid_until_ns')::BIGINT >= extract(epoch FROM clock_timestamp()) * 1000000000"
            " AND NOT EXISTS (SELECT 1 FROM oms_order_events e"
            " WHERE e.venue = r.venue AND e.account_id = r.account_id"
            " AND e.fencing_token = r.fencing_token"
            " AND (e.kind = 'shutdown' OR (e.kind = 'reconciliation_request_reused' AND e.created_at >= r.created_at)))"
            " AND NOT EXISTS (SELECT 1 FROM oms_order_events newer"
            " WHERE newer.venue = r.venue AND newer.account_id = r.account_id"
            " AND newer.kind IN ('order_status', 'execution')"
            " AND newer.event_id > r.event_id_watermark)"
            " FROM oms_reconciliations r WHERE r.venue = %s AND r.account_id = %s"
            " ORDER BY r.reconciliation_id DESC LIMIT 1",
            (self._lease.fencing_token, *self._key),
        )
        row = cursor.fetchone()
        if row is None or not row[0]:
            return False
        cursor.execute(
            "SELECT 1 FROM intents WHERE venue = %s AND account_id = %s"
            " AND (state IN ('unknown', 'pending_cancel')"
            " OR (state = 'sent' AND broker_order_id IS NULL AND client_order_id IS DISTINCT FROM %s))"
            " LIMIT 1",
            (*self._key, marked_client_id),
        )
        return cursor.fetchone() is None

    def _mark_dispatch(
        self, client_id: str, submission_id: str, operation: Operation
    ) -> tuple[OrderRecord, bool]:
        """Commit one immutable submit or cancel attempt before broker I/O.

        Args:
            client_id: Recorded local order identity.
            submission_id: Unique durable identity for this attempt.
            operation: Submit or cancel operation to mark.

        Returns:
            Pair of current order projection and whether this call created the marker.

        Raises:
            ValueError: If the submission identity is blank.
            OrderError: If the order or operation prerequisites are invalid.
        """
        if not submission_id.strip():
            raise ValueError("a durable dispatch requires a submission identifier")
        with self._transaction() as cursor:
            order = self._get_order(cursor, client_id)
            if order is None:
                raise OrderError("dispatch requires a recorded intent in the current scope")
            if operation == "submit":
                if order.state is not OrderState.INTENT:
                    return order, False
                if not self._ready(cursor) or not self._can_replace(cursor, order):
                    raise OrderError(
                        "dispatch requires clean reconciliation and terminal replacement predecessor"
                    )
                target = OrderState.SENT
            else:
                if order.state in TERMINAL | {OrderState.PENDING_CANCEL, OrderState.UNKNOWN}:
                    return order, False
                if order.broker_order_id is None:
                    raise OrderError("cancel requires a known broker order identifier")
                target = OrderState.PENDING_CANCEL
            cursor.execute(
                "SELECT client_order_id, operation FROM oms_submissions WHERE venue = %s AND account_id = %s"
                " AND submission_id = %s",
                (*self._key, submission_id),
            )
            previous_submission = cursor.fetchone()
            if previous_submission is not None and tuple(previous_submission) != (
                client_id,
                operation,
            ):
                self._latch(
                    cursor, "submission_conflict", {"submission_id": submission_id}, client_id
                )
                return order, False
            cursor.execute(
                "INSERT INTO oms_submissions (venue, account_id, submission_id, client_order_id, operation,"
                " fencing_token) VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (*self._key, submission_id, client_id, operation, self._lease.fencing_token),
            )
            if cursor.rowcount != 1:
                return order, False
            order.transition(target)
            self._save_order(cursor, order)
            self._event(
                cursor,
                "dispatch_marked",
                {"submission_id": submission_id, "operation": operation},
                client_id,
            )
            return order, True

    def _can_replace(self, cursor: Any, order: OrderRecord) -> bool:
        """Allow a replacement only after its predecessor reaches a terminal state.

        Args:
            cursor: Cursor in the active transaction.
            order: Replacement order whose predecessor and quantity are checked.

        Returns:
            Whether the predecessor is safely replaceable under final reconciliation.
        """
        predecessor_id = order.intent.replaces_order_id
        if predecessor_id is None:
            return True
        predecessor = self._get_order(cursor, predecessor_id)
        if predecessor is None:
            return False
        if predecessor.state is OrderState.REJECTED:
            return True
        if predecessor.state not in {OrderState.CANCELED, OrderState.EXPIRED}:
            return False
        if order.intent.lots > predecessor.remaining_lots:
            return False
        cursor.execute(
            "SELECT EXISTS (SELECT 1 FROM oms_order_events e JOIN oms_reconciliations rec"
            " ON rec.venue = e.venue AND rec.account_id = e.account_id AND rec.clean"
            " AND rec.event_id_watermark > e.event_id"
            " AND (rec.snapshot->>'as_of_ns')::BIGINT >= (e.payload->>'source_ns')::BIGINT"
            " AND (rec.snapshot->>'execution_final_through_ns')::BIGINT"
            "   >= (rec.snapshot->>'as_of_ns')::BIGINT"
            " AND NOT EXISTS (SELECT 1 FROM oms_order_events late"
            "   WHERE late.venue = e.venue AND late.account_id = e.account_id"
            "   AND late.client_order_id = e.client_order_id AND late.kind = 'execution'"
            "   AND late.event_id > rec.event_id_watermark)"
            " WHERE e.venue = %s AND e.account_id = %s AND e.client_order_id = %s"
            " AND e.kind = 'order_status' AND e.payload->>'status' = %s)",
            (*self._key, predecessor_id, predecessor.state.value),
        )
        return bool(cursor.fetchone()[0])

    def dispatch(
        self, client_id: str, submission_id: str, send: Callable[[OrderIntent], str]
    ) -> DispatchResult:
        """Commit a submit marker, then invoke the broker under a fresh lease validation.

        Args:
            client_id: Recorded client order identity to submit.
            submission_id: Durable unique identity for this broker-send attempt.
            send: Broker callback receiving the immutable order intent and
                returning the broker order identifier.

        Returns:
            Durable state and broker identifier after sending or idempotent replay.

        Raises:
            ValueError: If ``submission_id`` is blank.
            OrderError: If the intent is absent, dispatch prerequisites fail, or
                the committed marker is superseded before broker I/O.
        """
        return self._dispatch(client_id, submission_id, "submit", lambda order: send(order.intent))

    def cancel(
        self, client_id: str, submission_id: str, send_cancel: Callable[[str], None]
    ) -> DispatchResult:
        """Commit a cancel marker before invoking the broker's cancel operation.

        Args:
            client_id: Recorded client order identity to cancel.
            submission_id: Durable unique identity for this cancel attempt.
            send_cancel: Broker callback receiving the known broker order ID.

        Returns:
            Durable state and broker identifier after cancellation or replay.

        Raises:
            ValueError: If ``submission_id`` is blank.
            OrderError: If the order has no known broker identifier or its marker
                is superseded before broker I/O.
        """

        def send(order: OrderRecord) -> None:
            """Send cancellation for the recorded broker order identifier.

            Args:
                order: Persisted order containing the broker ID to cancel.
            """
            if order.broker_order_id is None:
                raise OrderError("cancel lost its broker order identifier")
            send_cancel(order.broker_order_id)

        return self._dispatch(client_id, submission_id, "cancel", send)

    def _dispatch(
        self,
        client_id: str,
        submission_id: str,
        operation: Operation,
        send: Callable[[OrderRecord], str | None],
    ) -> DispatchResult:
        """Revalidate the committed marker and dispatch without reusing its identity.

        Args:
            client_id: Recorded local order identity.
            submission_id: Unique durable dispatch identity.
            operation: Submit or cancel operation.
            send: Broker callback invoked with the current order projection.

        Returns:
            Durable state and broker ID after dispatch or idempotent replay.

        Raises:
            ValueError: If the submission identity is blank.
            OrderError: If the marker is invalid or superseded before broker I/O.
        """
        order, marked = self._mark_dispatch(client_id, submission_id, operation)
        if not marked:
            return DispatchResult(order.state, order.broker_order_id)
        with self._transaction() as cursor:
            current = self._get_order(cursor, client_id)
            if current is None or current.state is not order.state:
                raise OrderError("dispatch marker was superseded before broker I/O")
            if operation == "submit" and not self._ready(cursor, marked_client_id=client_id):
                self._mark_unknown(cursor, current, "dispatch_blocked_after_marker")
            else:
                LeaseStore.lock_for_write(cursor, self._lease)
                self._send_marked(cursor, current, send, operation)
            return DispatchResult(current.state, current.broker_order_id)

    def _send_marked(
        self,
        cursor: Any,
        order: OrderRecord,
        send: Callable[[OrderRecord], str | None],
        operation: Operation,
    ) -> None:
        """Invoke the broker and retain UNKNOWN when the outcome is ambiguous.

        Args:
            cursor: Cursor in the active transaction.
            order: Order carrying the committed dispatch marker.
            send: Broker operation callback.
            operation: Submit or cancel operation being sent.

        Returns:
            ``None``; records returned dispatch evidence or an uncertain outcome.
        """
        try:
            broker_id = send(order)
        except BrokerError:
            self._mark_unknown(cursor, order, "broker_dispatch_ambiguous")
            return
        if operation == "submit":
            if not broker_id or not self._bind_broker_id(cursor, order, broker_id):
                self._mark_unknown(cursor, order, "broker_identity_unresolved")
                return
            self._save_order(cursor, order)
        self._event(
            cursor,
            "dispatch_returned",
            {"broker_order_id": order.broker_order_id, "operation": operation},
            order.intent.client_order_id,
        )

    def _mark_unknown(self, cursor: Any, order: OrderRecord, reason: str) -> None:
        """Persist an uncertain broker outcome and block new account entries.

        Args:
            cursor: Cursor in the active transaction.
            order: Order whose outcome cannot be established.
            reason: Stable explanation recorded with the unknown event.

        Returns:
            ``None``; moves the order to ``UNKNOWN`` and appends its event.
        """
        order.transition(OrderState.UNKNOWN)
        self._save_order(cursor, order)
        self._event(cursor, "order_unknown", {"reason": reason}, order.intent.client_order_id)

    def disable_entries(self) -> None:
        """Block dispatch for the current lease epoch before shutdown starts.

        Appends a shutdown event so subsequent readiness checks reject entries.
        """
        with self._transaction() as cursor:
            self._event(cursor, "shutdown", {})

    def recover(self) -> None:
        """Mark uncertain sends and cancels UNKNOWN after ownership is acquired.

        Orders left ``SENT`` or ``PENDING_CANCEL`` by a prior owner require
        reconciliation before the account can accept new entries.
        """
        with self._transaction() as cursor:
            for order in self._orders(cursor).values():
                if order.state in {OrderState.SENT, OrderState.PENDING_CANCEL}:
                    self._mark_unknown(cursor, order, "recovered_dispatch")

    def _bind_broker_id(self, cursor: Any, order: OrderRecord, broker_id: str) -> bool:
        """Bind a broker ID only when no other order in scope owns it.

        Args:
            cursor: Cursor in the active transaction.
            order: Order receiving the broker identity.
            broker_id: Non-empty broker-assigned order identity.

        Returns:
            Whether the identity is valid and unclaimed; mutates ``order`` on success.
        """
        client_id = order.intent.client_order_id
        cursor.execute(
            "SELECT client_order_id FROM intents WHERE venue = %s AND account_id = %s AND broker_order_id = %s",
            (*self._key, broker_id),
        )
        row = cursor.fetchone()
        if (
            not broker_id
            or order.broker_order_id not in (None, broker_id)
            or (row and row[0] != client_id)
        ):
            return False
        order.broker_order_id = broker_id
        return True

    def apply_report(self, report: BrokerOrderReport) -> bool:
        """Apply one status atomically and quarantine contradictory evidence.

        Args:
            report: Broker status carrying scope, client/broker IDs and sequence.

        Returns:
            ``True`` when the order projection changed; ``False`` for rejected,
            contradictory, duplicate, or stale evidence.
        """
        with self._transaction() as cursor:
            return self._apply_report(cursor, report)

    def _apply_report(self, cursor: Any, report: BrokerOrderReport) -> bool:
        """Apply a scoped broker status or latch contradictory evidence.

        Args:
            cursor: Cursor in the active transaction.
            report: Broker status update to validate and project.

        Returns:
            Whether the order projection accepted a newer status.
        """
        client_id = report.client_order_id
        order = self._get_order(cursor, client_id)
        status = REPORT_STATES.get(report.status)
        if (
            report.scope != self.scope
            or order is None
            or status is None
            or not self._bind_broker_id(cursor, order, report.broker_order_id)
        ):
            self._latch(cursor, "invalid_order_report", asdict(report), client_id)
            return False
        try:
            if (
                order.state is OrderState.UNKNOWN
                and status not in TERMINAL
                and self._cancel_marked(cursor, client_id)
            ):
                order.transition(OrderState.PENDING_CANCEL)
                self._save_order(cursor, order)
                self._event(cursor, "cancel_still_pending", asdict(report), client_id)
            changed = order.apply_status(status, report.sequence, report.reason, epoch=report.epoch)
        except OrderError as exc:
            self._latch(
                cursor, "invalid_order_report", {**asdict(report), "error": str(exc)}, client_id
            )
            return False
        if changed:
            self._save_order(cursor, order)
            self._event(cursor, "order_status", asdict(report), client_id)
        return changed

    def _cancel_marked(self, cursor: Any, client_id: str) -> bool:
        """Check whether a durable cancel attempt exists for the client order.

        Args:
            cursor: Cursor in the active transaction.
            client_id: Local order identity to check.

        Returns:
            Whether a cancel submission marker exists in this broker scope.
        """
        cursor.execute(
            "SELECT 1 FROM oms_submissions WHERE venue = %s AND account_id = %s AND client_order_id = %s"
            " AND operation = 'cancel'",
            (*self._key, client_id),
        )
        return cursor.fetchone() is not None

    def apply_execution(self, execution: Execution) -> bool:
        """Commit the order projection, fill and ledger/outbox evidence together.

        Args:
            execution: Scoped fill with economic identity and broker sequence.

        Returns:
            ``True`` when a new fill was applied; ``False`` when it was a valid
            duplicate or was quarantined as invalid evidence.
        """
        with self._transaction() as cursor:
            return self._apply_execution(cursor, execution)

    def _apply_execution(self, cursor: Any, execution: Execution) -> bool:
        """Deduplicate and atomically project one scoped fill and its ledger event.

        Args:
            cursor: Cursor in the active transaction.
            execution: Fill evidence to attribute, validate, and apply.

        Returns:
            ``True`` for a newly persisted fill; ``False`` for duplicate or invalid evidence.
        """
        order = self._find_fill_order(cursor, execution)
        body = asdict(execution)
        try:
            if order is None or execution.scope != self.scope:
                raise OrderError("execution cannot be attributed in the current scope")
            order.validate_execution(execution)
            digest = payload_hash({"economic_identity": execution.economic_identity})
            client_id = order.intent.client_order_id
            cursor.execute(
                "SELECT client_order_id, payload_hash FROM fills WHERE venue = %s AND account_id = %s"
                " AND execution_id = %s",
                (*self._key, execution.execution_id),
            )
            prior = cursor.fetchone()
            if prior is not None:
                if tuple(prior) != (client_id, digest):
                    raise OrderError("execution identifier reused with different economic data")
                return False
            if not self._bind_broker_id(cursor, order, execution.broker_order_id):
                raise OrderError("execution broker identifier belongs to another order")
            order.apply_execution(execution)
        except OrderError as exc:
            self._latch(
                cursor, "invalid_execution", {**body, "error": str(exc)}, execution.client_order_id
            )
            return False
        cursor.execute(
            "INSERT INTO fills (venue, account_id, execution_id, client_order_id, lots, price_ticks,"
            " broker_sequence, payload, payload_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                *self._key,
                execution.execution_id,
                client_id,
                execution.lots,
                execution.price_ticks,
                execution.sequence,
                json.dumps(body, sort_keys=True),
                digest,
            ),
        )
        self._save_order(cursor, order)
        self._event(cursor, "execution", body, client_id)
        return True

    def _find_fill_order(self, cursor: Any, execution: Execution) -> OrderRecord | None:
        """Resolve a fill by client ID or by its already-bound broker ID.

        Args:
            cursor: Cursor in the active transaction.
            execution: Fill carrying local and/or broker order identity.

        Returns:
            Matching order projection, or ``None`` when identity is unresolved.
        """
        if execution.client_order_id:
            return self._get_order(cursor, execution.client_order_id)
        cursor.execute(
            "SELECT client_order_id FROM intents WHERE venue = %s AND account_id = %s AND broker_order_id = %s",
            (*self._key, execution.broker_order_id),
        )
        row = cursor.fetchone()
        return self._get_order(cursor, row[0]) if row is not None else None

    def _orders(self, cursor: Any) -> dict[str, OrderRecord]:
        """Load all order projections keyed by client order identity.

        Args:
            cursor: Cursor in the active transaction.

        Returns:
            Mapping from each scoped client order ID to its reconstructed record.
        """
        cursor.execute(
            "SELECT payload, state, broker_order_id, filled_lots, sequence_epoch, status_sequence"
            " FROM intents WHERE venue = %s AND account_id = %s",
            self._key,
        )
        orders = [_order_from_row(row) for row in cursor.fetchall()]
        return {order.intent.client_order_id: order for order in orders}

    def _fill_ledger(self, cursor: Any) -> tuple[dict[str, int], set[str]]:
        """Rebuild net positions and execution IDs from persisted fills.

        Args:
            cursor: Cursor in the active transaction.

        Returns:
            Pair of symbol-keyed signed net lots and all persisted execution IDs.
        """
        cursor.execute(
            "SELECT f.execution_id, i.symbol, i.side, f.lots FROM fills f"
            " JOIN intents i USING (venue, account_id, client_order_id)"
            " WHERE f.venue = %s AND f.account_id = %s",
            self._key,
        )
        net_lots: dict[str, int] = {}
        execution_ids: set[str] = set()
        for execution_id, symbol, side, lots in cursor.fetchall():
            net_lots[symbol] = net_lots.get(symbol, 0) + (lots if side == Side.BUY else -lots)
            execution_ids.add(execution_id)
        return net_lots, execution_ids

    def reconcile(
        self, snapshot: BrokerSnapshot, *, now_ns: int, max_age_ns: int
    ) -> ReconciliationReport:
        """Apply complete, scoped evidence and persist its reconciliation outcome.

        Args:
            snapshot: Broker snapshot with explicit coverage and finality bounds.
            now_ns: Current time in Unix nanoseconds for freshness validation.
            max_age_ns: Maximum permitted snapshot age in nanoseconds.

        Returns:
            Reconciliation result, including incomplete reasons when coverage,
            request identity, chronology, or freshness checks fail.
        """
        with self._transaction() as cursor:
            orders = self._orders(cursor)
            required_from_ns = min(
                (
                    order.intent.created_ns
                    for order in orders.values()
                    if order.state is not OrderState.INTENT
                ),
                default=snapshot.as_of_ns,
            )
            errors = snapshot.coverage_errors(self.scope, required_from_ns)
            cursor.execute(
                "SELECT 1 FROM oms_reconciliations WHERE venue = %s AND account_id = %s AND request_id = %s",
                (*self._key, snapshot.request_id),
            )
            if cursor.fetchone() is not None:
                self._event(
                    cursor, "reconciliation_request_reused", {"request_id": snapshot.request_id}
                )
                return ReconciliationReport(incomplete=["request_reused"])
            cursor.execute(
                "SELECT MAX((snapshot->>'as_of_ns')::BIGINT) FROM oms_reconciliations"
                " WHERE venue = %s AND account_id = %s AND clean",
                self._key,
            )
            last_clean_ns = cursor.fetchone()[0]
            if last_clean_ns is not None and snapshot.as_of_ns < last_clean_ns:
                errors.append("snapshot_order")
            if not 0 <= now_ns - snapshot.as_of_ns <= max_age_ns:
                errors.append("snapshot_age")
            if errors:
                result = ReconciliationReport(incomplete=errors)
            else:
                result = self._apply_snapshot(cursor, snapshot)
            self._record_reconciliation(cursor, snapshot, result, snapshot.as_of_ns + max_age_ns)
            return result

    def _apply_snapshot(self, cursor: Any, snapshot: BrokerSnapshot) -> ReconciliationReport:
        """Project snapshot evidence before comparing account orders and positions.

        Args:
            cursor: Cursor in the active transaction.
            snapshot: Complete scoped broker snapshot being reconciled.

        Returns:
            Reconciliation comparison of the snapshot with the updated durable ledger.
        """
        for report in (*snapshot.open_orders, *snapshot.completed_orders):
            order = self._get_order(cursor, report.client_order_id)
            if (
                order is not None
                and order.state is not OrderState.INTENT
                and self._bind_broker_id(cursor, order, report.broker_order_id)
            ):
                self._save_order(cursor, order)
        for fill in snapshot.executions:
            self._apply_execution(cursor, fill)
        for report in (*snapshot.open_orders, *snapshot.completed_orders):
            self._apply_report(cursor, report)
        orders = self._orders(cursor)
        positions, execution_ids = self._fill_ledger(cursor)
        return reconcile_snapshot(snapshot, self.scope, orders, positions, execution_ids)

    def _record_reconciliation(
        self,
        cursor: Any,
        snapshot: BrokerSnapshot,
        result: ReconciliationReport,
        valid_until_ns: int,
    ) -> None:
        """Persist the complete source snapshot and its bounded validity window.

        Args:
            cursor: Cursor in the active transaction.
            snapshot: Source broker evidence used for the reconciliation.
            result: Reconciliation outcome and any incomplete reasons.
            valid_until_ns: UTC nanosecond expiry of the snapshot's freshness window.

        Returns:
            ``None``; records snapshot, outcome, and lease fencing token.
        """
        body = asdict(snapshot)
        body["complete"] = sorted(snapshot.complete)
        body["valid_until_ns"] = valid_until_ns
        cursor.execute(
            "SELECT COALESCE(MAX(event_id), 0) FROM oms_order_events"
            " WHERE venue = %s AND account_id = %s",
            self._key,
        )
        event_id_watermark = int(cursor.fetchone()[0])
        cursor.execute(
            "INSERT INTO oms_reconciliations (venue, account_id, request_id, fencing_token, snapshot, result, clean, event_id_watermark)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (
                *self._key,
                snapshot.request_id,
                self._lease.fencing_token,
                json.dumps(body, sort_keys=True),
                json.dumps(asdict(result), sort_keys=True),
                result.clean,
                event_id_watermark,
            ),
        )

    def load(self) -> tuple[dict[str, OrderRecord], dict[str, int]]:
        """Load the account's authoritative order and position projections.

        Returns:
            Pair of client-ID keyed order records and symbol keyed signed net
            lots reconstructed from persisted fills.
        """
        with self._transaction() as cursor:
            positions, _ = self._fill_ledger(cursor)
            return self._orders(cursor), positions


def _order_from_row(row: tuple[Any, ...]) -> OrderRecord:
    """Restore an order record from the selected PostgreSQL projection columns.

    Args:
        row: Payload, lifecycle state, broker ID, filled lots, sequence epoch,
            and status sequence in the SELECT order used by this module.

    Returns:
        Reconstructed order with the persisted status sequence also used as its
        last-sequence watermark.
    """
    payload, state, broker_order_id, filled_lots, epoch, sequence = row
    return OrderRecord(
        OrderIntent.from_payload(payload),
        OrderState(state),
        broker_order_id,
        int(filled_lots),
        sequence_epoch=int(epoch),
        status_sequence=int(sequence),
        last_sequence=int(sequence),
    )
