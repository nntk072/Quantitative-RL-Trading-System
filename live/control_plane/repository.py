"""Repositories over the control store: fenced leases, idempotent intents and fills, and the outbox.

All writes use parameterised SQL (psycopg style, ``%s``). Idempotency comes from unique keys: a second
insert of the same client order id or execution id returns the existing row instead of writing again,
so a restart or a replayed message cannot create a duplicate trade intent or fill.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any


class LeaseError(RuntimeError):
    """A lease is held by another owner, or the caller's fencing token is stale."""


@dataclass(frozen=True, slots=True)
class Lease:
    """A granted lease: the owner and the fencing token every later write must present."""

    lease_name: str
    owner_id: str
    fencing_token: int


class LeaseStore:
    """Fenced leases. A new owner always receives a larger token than any earlier owner."""

    def __init__(self, connection: Any) -> None:
        """Bind to a connection.

        Args:
            connection: An open DB-API connection.
        """
        self._conn = connection

    def acquire(self, lease_name: str, owner_id: str, now: datetime, expires_at: datetime) -> Lease:
        """Take the lease when it is free or expired; the fencing token increases on each takeover.

        Args:
            lease_name: The lease to take.
            owner_id: The caller's identity.
            now: Current time.
            expires_at: When the lease expires unless renewed.

        Returns:
            The granted lease.

        Raises:
            LeaseError: If another owner holds an unexpired lease.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO control_leases (lease_name, owner_id, fencing_token, expires_at)"
                " VALUES (%s, %s, 1, %s)"
                " ON CONFLICT (lease_name) DO UPDATE SET"
                "   owner_id = EXCLUDED.owner_id,"
                "   fencing_token = control_leases.fencing_token + 1,"
                "   expires_at = EXCLUDED.expires_at"
                " WHERE control_leases.expires_at <= %s"
                " RETURNING fencing_token",
                (lease_name, owner_id, expires_at, now),
            )
            row = cursor.fetchone()
        self._conn.commit()
        if row is None:
            raise LeaseError(f"lease {lease_name} is held by another owner")
        return Lease(lease_name, owner_id, int(row[0]))

    def renew(self, lease: Lease, now: datetime, expires_at: datetime) -> None:
        """Extend a lease the caller still holds with its current token.

        Args:
            lease: The lease as granted.
            now: Current time.
            expires_at: New expiry.

        Raises:
            LeaseError: If the token is stale or the lease expired.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "UPDATE control_leases SET expires_at = %s"
                " WHERE lease_name = %s AND owner_id = %s AND fencing_token = %s AND expires_at > %s",
                (expires_at, lease.lease_name, lease.owner_id, lease.fencing_token, now),
            )
            updated = cursor.rowcount
        self._conn.commit()
        if updated != 1:
            raise LeaseError(
                f"lease {lease.lease_name} cannot be renewed with token {lease.fencing_token}"
            )

    def check(self, lease: Lease, now: datetime) -> None:
        """Refuse a write from a holder whose token is no longer the current one.

        Args:
            lease: The caller's lease.
            now: Current time.

        Raises:
            LeaseError: If the lease is not held with this token now.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM control_leases WHERE lease_name = %s AND owner_id = %s"
                " AND fencing_token = %s AND expires_at > %s",
                (lease.lease_name, lease.owner_id, lease.fencing_token, now),
            )
            row = cursor.fetchone()
        if row is None:
            raise LeaseError(f"fencing token {lease.fencing_token} is stale for {lease.lease_name}")


class IntentStore:
    """Trade intents keyed by client order id, so a replayed intent is recognised and not stored twice."""

    def __init__(self, connection: Any) -> None:
        """Bind to a connection.

        Args:
            connection: An open DB-API connection.
        """
        self._conn = connection

    def record(
        self,
        client_order_id: str,
        run_id: str,
        symbol: str,
        side: str,
        kind: str,
        lots: int,
        limit_ticks: int | None,
    ) -> bool:
        """Store an intent once.

        Args:
            client_order_id: Idempotency key.
            run_id: Owning run.
            symbol: Instrument.
            side: ``buy`` or ``sell``.
            kind: ``market`` or ``limit``.
            lots: Positive lots.
            limit_ticks: Limit price for limit orders, otherwise None.

        Returns:
            True when the intent was new, False when it already existed.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO intents (client_order_id, run_id, symbol, side, kind, lots, limit_ticks, state)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, 'intent')"
                " ON CONFLICT (client_order_id) DO NOTHING",
                (client_order_id, run_id, symbol, side, kind, lots, limit_ticks),
            )
            inserted = cursor.rowcount
        self._conn.commit()
        return bool(inserted == 1)

    def set_state(self, client_order_id: str, state: str) -> None:
        """Update the recorded state of an intent.

        Args:
            client_order_id: Idempotency key.
            state: The new state name.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "UPDATE intents SET state = %s WHERE client_order_id = %s", (state, client_order_id)
            )
        self._conn.commit()


class FillStore:
    """Fills keyed by execution id; a replayed fill is ignored, never counted twice."""

    def __init__(self, connection: Any) -> None:
        """Bind to a connection.

        Args:
            connection: An open DB-API connection.
        """
        self._conn = connection

    def record(
        self,
        execution_id: str,
        client_order_id: str,
        lots: int,
        price_ticks: int,
        broker_sequence: int,
    ) -> bool:
        """Store a fill once.

        Args:
            execution_id: Broker execution id; a repeat is stored once.
            client_order_id: Client id of the order that filled.
            lots: Filled lots.
            price_ticks: Fill price in ticks.
            broker_sequence: Broker sequence number of the fill.

        Returns:
            True when the fill was new, False for a replay.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO fills (execution_id, client_order_id, lots, price_ticks, broker_sequence)"
                " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (execution_id) DO NOTHING",
                (execution_id, client_order_id, lots, price_ticks, broker_sequence),
            )
            inserted = cursor.rowcount
        self._conn.commit()
        return bool(inserted == 1)


class Outbox:
    """Idempotent outbox for external events.

    Write in the same transaction as the state change, publish later, and mark sent only after
    the publisher confirms.
    """

    def __init__(self, connection: Any) -> None:
        """Bind to a connection.

        Args:
            connection: An open DB-API connection.
        """
        self._conn = connection

    def enqueue(self, dedupe_key: str, topic: str, payload: dict[str, Any]) -> bool:
        """Queue one event; a repeated dedupe key queues nothing.

        Args:
            dedupe_key: Key that makes the event unique.
            topic: Event topic.
            payload: JSON-serializable event body.

        Returns:
            True when queued, False when the key was already present.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO outbox (dedupe_key, topic, payload) VALUES (%s, %s, %s)"
                " ON CONFLICT (dedupe_key) DO NOTHING",
                (dedupe_key, topic, json.dumps(payload, sort_keys=True)),
            )
            inserted = cursor.rowcount
        self._conn.commit()
        return bool(inserted == 1)

    def pending(self, limit: int) -> list[tuple[int, str, str, dict[str, Any]]]:
        """Return up to ``limit`` pending events in queue order: ``(id, topic, dedupe_key, payload)``.

        Args:
            limit: Maximum number of events to return.

        Returns:
            Pending events as (id, topic, dedupe_key, payload) tuples, in queue order.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, topic, dedupe_key, payload FROM outbox WHERE status = 'pending'"
                " ORDER BY id LIMIT %s",
                (limit,),
            )
            rows = cursor.fetchall()
        return [(int(r[0]), str(r[1]), str(r[2]), dict(r[3])) for r in rows]

    def mark_sent(self, event_id: int) -> None:
        """Mark one event sent after the publisher confirmed it.

        Args:
            event_id: The outbox row id.
        """
        with self._conn.cursor() as cursor:
            cursor.execute("UPDATE outbox SET status = 'sent' WHERE id = %s", (event_id,))
        self._conn.commit()
