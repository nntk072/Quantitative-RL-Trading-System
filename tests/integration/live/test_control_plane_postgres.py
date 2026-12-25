"""Control plane against a real PostgreSQL server (B8). Skipped unless ``PGDSN`` is set.

Runs the migration, then exercises the repository classes: a second lease owner is refused, a repeated intent,
fill and outbox key are each stored once. Uses a dedicated schema-less test run: it truncates the control-plane
tables first, so point ``PGDSN`` only at a disposable database.
"""

from __future__ import annotations

import datetime as dt
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg")

DSN = os.environ.get("PGDSN")
if not DSN:
    pytest.skip(
        "PGDSN not set: control-plane PostgreSQL test needs a disposable database",
        allow_module_level=True,
    )

from live.control_plane.migration_runner import MIGRATIONS_DIR, migrate  # noqa: E402
from live.control_plane.repository import (  # noqa: E402
    FillStore,
    IntentStore,
    LeaseError,
    LeaseStore,
    Outbox,
)


def test_control_plane_invariants_hold_on_postgres() -> None:
    now = dt.datetime.now(dt.UTC)
    with psycopg.connect(DSN) as conn:
        migrate(conn)
        conn.execute(
            "TRUNCATE intents, fills, outbox, control_leases, attempts, runs RESTART IDENTITY CASCADE"
        )
        conn.execute("INSERT INTO runs (run_id, manifest_sha256) VALUES ('run-1', %s)", ("a" * 64,))
        conn.commit()

        leases = LeaseStore(conn)
        leases.acquire("paper-runner", "owner-a", now, now + dt.timedelta(seconds=60))
        conn.commit()
        with pytest.raises(LeaseError):
            leases.acquire("paper-runner", "owner-b", now, now + dt.timedelta(seconds=60))
        conn.rollback()

        intents = IntentStore(conn)
        assert intents.record("coid-1", "run-1", "US100.cash", "buy", "market", 1, None) is True
        assert intents.record("coid-1", "run-1", "US100.cash", "buy", "market", 1, None) is False
        conn.commit()

        fills = FillStore(conn)
        assert fills.record("exec-1", "coid-1", 1, 21500, 1) is True
        assert fills.record("exec-1", "coid-1", 1, 21500, 1) is False
        conn.commit()

        outbox = Outbox(conn)
        assert outbox.enqueue("k-1", "fills", {"id": "exec-1"}) is True
        assert outbox.enqueue("k-1", "fills", {"id": "exec-1"}) is False
        conn.commit()
        assert len(outbox.pending(10)) == 1


@pytest.fixture
def isolated_control_plane() -> Iterator[Any]:
    """Run OMS checks in an isolated schema within the approved test database."""
    sql = pytest.importorskip("psycopg.sql")
    schema = sql.Identifier(f"qrl_oms_{uuid4().hex}")
    with psycopg.connect(DSN) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        conn.execute(sql.SQL("SET search_path TO {}").format(schema))
        conn.commit()
        try:
            migrate(conn)
            conn.execute(
                "INSERT INTO runs (run_id, manifest_sha256) VALUES ('run-1', %s)", ("a" * 64,)
            )
            conn.commit()
            yield conn
        finally:
            conn.rollback()
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
            conn.commit()


def test_oms_dispatch_recovery_late_fill_and_outbox_rollback(
    isolated_control_plane: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed dispatch marker survives failure and a failed fill commits no partial state."""
    from live.contract.orders import OrderRecord, OrderState
    from live.contract.reconcile import BrokerSnapshot, SnapshotPart
    from live.contract.value_objects import (
        AccountSnapshot,
        BrokerOrderReport,
        BrokerScope,
        Execution,
        OrderIntent,
        OrderKind,
        PositionSnapshot,
        Side,
    )
    from live.control_plane.oms import DurableOMS

    conn = isolated_control_plane
    scope = BrokerScope("venue", "acct")
    now = dt.datetime.now(dt.UTC)
    lease = LeaseStore(conn).acquire(
        DurableOMS.lease_name(scope), "owner", now, now + dt.timedelta(seconds=120)
    )
    oms = DurableOMS(conn, scope, lease)
    created = time.time_ns()
    complete = frozenset(SnapshotPart)
    initial = BrokerSnapshot(
        "startup",
        scope,
        created,
        created,
        complete,
        account=AccountSnapshot(10_000, 10_000, created, created, scope),
        protection_verified=True,
    )
    assert oms.reconcile(initial, now_ns=created, max_age_ns=60_000_000_000).clean
    assert oms.entry_ready()
    intent = OrderIntent(
        "i",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        2,
        None,
        created,
        scope=scope,
        strategy_id="strategy",
    )
    assert (
        oms.record_intent(
            intent,
            "run-1",
            reserved_risk_cents=500,
            max_total_risk_cents=500,
        ).state
        is OrderState.INTENT
    )
    assert (
        oms.record_intent(
            intent,
            "run-1",
            reserved_risk_cents=500,
            max_total_risk_cents=500,
        ).state
        is OrderState.INTENT
    )
    calls: list[str] = []

    def lost_after_send(command: OrderIntent) -> str:
        calls.append(command.client_order_id)
        raise ConnectionError("owner lost after broker send")

    with pytest.raises(ConnectionError, match="owner lost"):
        oms.dispatch("i", "submit-i", lost_after_send)
    recovered = DurableOMS(conn, scope, lease)
    recovered.recover()
    assert recovered.dispatch("i", "submit-i", lost_after_send).state is OrderState.UNKNOWN
    assert calls == ["i"]
    accepted = BrokerOrderReport(
        "b", "i", "accepted", "", created, created, 1, scope, filled_lots=0
    )
    assert recovered.apply_report(accepted)
    assert (
        recovered.cancel("i", "cancel-i", lambda broker_id: calls.append(broker_id)).state
        is OrderState.PENDING_CANCEL
    )
    canceled = BrokerOrderReport(
        "b", "i", "canceled", "", created, created, 3, scope, filled_lots=1
    )
    assert recovered.apply_report(canceled)
    fill = Execution("e", "b", "i", Side.BUY, 1, 100, created, created, 2, scope, "MES")

    def fail_outbox(*args: object) -> bool:
        raise ConnectionError("failed before fill commit")

    with monkeypatch.context() as patch:
        patch.setattr(Outbox, "enqueue_in_transaction", staticmethod(fail_outbox))
        with pytest.raises(ConnectionError, match="before fill commit"):
            recovered.apply_execution(fill)
    orders, positions = recovered.load()
    assert orders["i"].state is OrderState.CANCELED
    assert orders["i"].filled_lots == 0
    assert positions == {}
    assert recovered.apply_execution(fill)
    assert not recovered.apply_execution(fill)
    assert recovered.outstanding_risk_cents() == 500
    final = BrokerSnapshot(
        "final",
        scope,
        created,
        created,
        complete,
        account=AccountSnapshot(10_000, 10_000, created, created, scope),
        positions=(PositionSnapshot("MES", 1, created, created, scope),),
        completed_orders=(canceled,),
        executions=(fill,),
        protection_verified=True,
        execution_final_through_ns=created,
    )
    assert recovered.reconcile(final, now_ns=created, max_age_ns=60_000_000_000).clean
    assert recovered.outstanding_risk_cents() == 0
    late_fill = Execution(
        "e-late", "b", "i", Side.BUY, 1, 101, created + 1, created + 1, 4, scope, "MES"
    )
    assert recovered.apply_execution(late_fill)
    assert not recovered.entry_ready()
    assert recovered.outstanding_risk_cents() == 500
    replacement = OrderRecord(
        OrderIntent(
            "replacement",
            "MES",
            Side.BUY,
            OrderKind.LIMIT,
            1,
            102,
            created + 1,
            scope=scope,
            strategy_id="strategy",
            replaces_order_id="i",
        )
    )
    with conn.cursor() as cursor:
        assert not recovered._can_replace(cursor, replacement)
    conn.commit()

    settled = BrokerSnapshot(
        "settled",
        scope,
        created,
        created + 1,
        complete,
        account=AccountSnapshot(10_000, 10_000, created + 1, created + 1, scope),
        positions=(PositionSnapshot("MES", 2, created + 1, created + 1, scope),),
        completed_orders=(
            BrokerOrderReport(
                "b", "i", "canceled", "", created, created + 1, 3, scope, filled_lots=2
            ),
        ),
        executions=(fill, late_fill),
        protection_verified=True,
        execution_final_through_ns=created + 1,
    )
    assert recovered.reconcile(settled, now_ns=created + 1, max_age_ns=60_000_000_000).clean
    assert recovered.entry_ready()
    assert recovered.outstanding_risk_cents() == 0
    with conn.cursor() as cursor:
        assert not recovered._can_replace(cursor, replacement)
    conn.commit()
    assert recovered.load()[1] == {"MES": 2}
    with conn.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM outbox WHERE topic = 'oms.execution'")
        assert cursor.fetchone() == (2,)
    conn.rollback()


def test_oms_unknown_send_stays_blocked_after_restart_without_complete_broker_evidence(
    isolated_control_plane: Any,
) -> None:
    """An absent or incomplete broker view cannot resolve an ambiguous send after restart."""
    from live.contract.orders import OrderState
    from live.contract.reconcile import BrokerSnapshot, SnapshotPart
    from live.contract.value_objects import (
        AccountSnapshot,
        BrokerScope,
        OrderIntent,
        OrderKind,
        Side,
    )
    from live.control_plane.oms import DurableOMS

    conn = isolated_control_plane
    scope = BrokerScope("venue", "acct")
    now = dt.datetime.now(dt.UTC)
    lease = LeaseStore(conn).acquire(
        DurableOMS.lease_name(scope), "owner", now, now + dt.timedelta(seconds=120)
    )
    oms = DurableOMS(conn, scope, lease)
    created = time.time_ns()
    complete = frozenset(SnapshotPart)
    initial = BrokerSnapshot(
        "startup-unknown-restart",
        scope,
        created,
        created,
        complete,
        account=AccountSnapshot(10_000, 10_000, created, created, scope),
        protection_verified=True,
    )
    assert oms.reconcile(initial, now_ns=created, max_age_ns=60_000_000_000).clean
    assert oms.entry_ready()
    intent = OrderIntent(
        "unknown-after-restart",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        created,
        scope=scope,
        strategy_id="strategy",
    )
    oms.record_intent(intent, "run-1", reserved_risk_cents=100, max_total_risk_cents=500)

    def ambiguous_send(command: OrderIntent) -> str:
        raise ConnectionError("connection lost after send")

    with pytest.raises(ConnectionError, match="after send"):
        oms.dispatch(intent.client_order_id, "submit-unknown", ambiguous_send)

    # Constructing a fresh OMS is the restart boundary. No startup snapshot is
    # supplied, so its recovered UNKNOWN order must continue blocking entries.
    restarted = DurableOMS(conn, scope, lease)
    restarted.recover()
    orders, _ = restarted.load()
    assert orders[intent.client_order_id].state is OrderState.UNKNOWN
    assert not restarted.entry_ready()

    incomplete = BrokerSnapshot(
        "incomplete-after-restart",
        scope,
        created,
        created,
        complete - {SnapshotPart.OPEN_ORDERS, SnapshotPart.COMPLETED_ORDERS},
        account=AccountSnapshot(10_000, 10_000, created, created, scope),
        protection_verified=True,
    )
    result = restarted.reconcile(incomplete, now_ns=created, max_age_ns=60_000_000_000)
    assert not result.clean
    assert "open_orders" in result.incomplete
    assert "completed_orders" in result.incomplete
    orders, _ = restarted.load()
    assert orders[intent.client_order_id].state is OrderState.UNKNOWN
    assert not restarted.entry_ready()


def test_oms_serializes_concurrent_total_risk_admission(isolated_control_plane: Any) -> None:
    """The account lease allows only one reservation when concurrent orders exceed the cap."""
    from psycopg import sql

    from live.contract.orders import OrderState
    from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side
    from live.control_plane.oms import DurableOMS, RiskReservationLimitError
    from live.control_plane.repository import LeaseStore

    fixture_connection = isolated_control_plane
    schema_row = fixture_connection.execute("SELECT current_schema()").fetchone()
    assert schema_row is not None
    schema = sql.Identifier(schema_row[0])
    scope = BrokerScope("venue", "acct")
    now = dt.datetime.now(dt.UTC)
    lease = LeaseStore(fixture_connection).acquire(
        DurableOMS.lease_name(scope), "owner", now, now + dt.timedelta(seconds=120)
    )
    fixture_connection.commit()
    connections = [psycopg.connect(DSN), psycopg.connect(DSN)]
    try:
        for connection in connections:
            connection.execute(sql.SQL("SET search_path TO {}").format(schema))
            connection.commit()
        barrier = Barrier(2)

        def reserve(index: int) -> str:
            intent = OrderIntent(
                f"risk-{index}",
                "MES",
                Side.BUY,
                OrderKind.MARKET,
                1,
                None,
                time.time_ns(),
                scope=scope,
                strategy_id="strategy",
            )
            barrier.wait()
            try:
                order = DurableOMS(connections[index], scope, lease).record_intent(
                    intent,
                    "run-1",
                    reserved_risk_cents=100,
                    max_total_risk_cents=150,
                )
                return "admitted" if order.state is OrderState.INTENT else "unexpected"
            except RiskReservationLimitError:
                return "risk_limit"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(reserve, range(2)))
        assert sorted(outcomes) == ["admitted", "risk_limit"]
        reservation_row = fixture_connection.execute(
            "SELECT COALESCE(SUM(risk_cents), 0) FROM oms_reservations"
        ).fetchone()
        assert reservation_row is not None and reservation_row[0] == 100
    finally:
        for connection in connections:
            connection.close()


def test_oms_client_order_identity_conflict_is_global_across_scopes(
    isolated_control_plane: Any,
) -> None:
    """A globally unique client ID reused by another account latches an identity conflict."""
    from live.contract.orders import OrderError
    from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side
    from live.control_plane.oms import DurableOMS
    from live.control_plane.repository import LeaseStore

    conn = isolated_control_plane
    now = dt.datetime.now(dt.UTC)
    first_scope = BrokerScope("venue", "acct-1")
    second_scope = BrokerScope("venue", "acct-2")
    leases = LeaseStore(conn)
    first_lease = leases.acquire(
        DurableOMS.lease_name(first_scope), "owner-1", now, now + dt.timedelta(seconds=120)
    )
    second_lease = leases.acquire(
        DurableOMS.lease_name(second_scope), "owner-2", now, now + dt.timedelta(seconds=120)
    )
    conn.commit()
    first_intent = OrderIntent(
        "shared-client-id",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        time.time_ns(),
        scope=first_scope,
        strategy_id="strategy",
    )
    second_intent = OrderIntent(
        "shared-client-id",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        time.time_ns(),
        scope=second_scope,
        strategy_id="strategy",
    )
    DurableOMS(conn, first_scope, first_lease).record_intent(
        first_intent, "run-1", reserved_risk_cents=100, max_total_risk_cents=500
    )
    with pytest.raises(OrderError, match="immutable intent identity reused"):
        DurableOMS(conn, second_scope, second_lease).record_intent(
            second_intent, "run-1", reserved_risk_cents=100, max_total_risk_cents=500
        )
    latch = conn.execute(
        "SELECT COUNT(*) FROM oms_risk_latches"
        " WHERE venue = %s AND account_id = %s AND kind = 'intent_conflict'",
        (second_scope.venue, second_scope.account_id),
    ).fetchone()
    assert latch is not None and latch[0] == 1
    reservations = conn.execute("SELECT COUNT(*) FROM oms_reservations").fetchone()
    assert reservations is not None and reservations[0] == 1


def test_oms_concurrent_global_client_order_conflict_commits_latch(
    isolated_control_plane: Any,
) -> None:
    """Different account leases cannot race past the global client-order primary key."""
    from psycopg import sql

    from live.contract.orders import OrderError
    from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side
    from live.control_plane.oms import DurableOMS
    from live.control_plane.repository import LeaseStore

    conn = isolated_control_plane
    schema_row = conn.execute("SELECT current_schema()").fetchone()
    assert schema_row is not None
    schema = sql.Identifier(schema_row[0])
    now = dt.datetime.now(dt.UTC)
    scopes = (BrokerScope("venue", "acct-1"), BrokerScope("venue", "acct-2"))
    leases = tuple(
        LeaseStore(conn).acquire(
            DurableOMS.lease_name(scope), f"owner-{index}", now, now + dt.timedelta(seconds=120)
        )
        for index, scope in enumerate(scopes, start=1)
    )
    conn.commit()
    connections = [psycopg.connect(DSN), psycopg.connect(DSN)]
    try:
        for connection in connections:
            connection.execute(sql.SQL("SET search_path TO {}").format(schema))
            connection.commit()
        barrier = Barrier(2)

        def reserve(index: int) -> str:
            intent = OrderIntent(
                "racing-client-id",
                "MES",
                Side.BUY,
                OrderKind.MARKET,
                1,
                None,
                time.time_ns(),
                scope=scopes[index],
                strategy_id="strategy",
            )
            barrier.wait()
            try:
                DurableOMS(connections[index], scopes[index], leases[index]).record_intent(
                    intent,
                    "run-1",
                    reserved_risk_cents=100,
                    max_total_risk_cents=500,
                )
                return "admitted"
            except OrderError as exc:
                if "immutable intent identity reused" not in str(exc):
                    raise
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(reserve, range(2)))
        assert sorted(outcomes) == ["admitted", "conflict"]
        latch = conn.execute(
            "SELECT COUNT(*) FROM oms_risk_latches WHERE kind = 'intent_conflict'"
        ).fetchone()
        assert latch is not None and latch[0] == 1
        reservations = conn.execute("SELECT COUNT(*) FROM oms_reservations").fetchone()
        assert reservations is not None and reservations[0] == 1
    finally:
        for connection in connections:
            connection.close()


def test_migration_0002_preserves_legacy_control_plane_rows(tmp_path: Any) -> None:
    """Applying the OMS migration preserves legacy rows and hydrates fill state once."""
    sql = pytest.importorskip("psycopg.sql")
    schema = sql.Identifier(f"qrl_migration_{uuid4().hex}")
    legacy_migrations = tmp_path / "migrations"
    legacy_migrations.mkdir()
    (legacy_migrations / "0001_init.sql").write_text(
        (MIGRATIONS_DIR / "0001_init.sql").read_text(encoding="utf-8"), encoding="utf-8"
    )

    with psycopg.connect(DSN) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        conn.execute(sql.SQL("SET search_path TO {}").format(schema))
        conn.commit()
        try:
            assert migrate(conn, legacy_migrations) == ["0001_init.sql"]
            conn.execute(
                "INSERT INTO runs (run_id, manifest_sha256) VALUES (%s, %s)",
                ("legacy-run", "a" * 64),
            )
            conn.execute(
                "INSERT INTO intents "
                "(client_order_id, run_id, symbol, side, kind, lots, state) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s), (%s, %s, %s, %s, %s, %s, %s)",
                (
                    "partial-order",
                    "legacy-run",
                    "US100.cash",
                    "buy",
                    "market",
                    3,
                    "sent",
                    "filled-order",
                    "legacy-run",
                    "US500.cash",
                    "sell",
                    "limit",
                    2,
                    "acked",
                ),
            )
            conn.execute(
                "INSERT INTO fills (execution_id, client_order_id, lots, price_ticks, broker_sequence) "
                "VALUES (%s, %s, %s, %s, %s), (%s, %s, %s, %s, %s)",
                (
                    "partial-fill",
                    "partial-order",
                    1,
                    21_500,
                    7,
                    "full-fill",
                    "filled-order",
                    2,
                    5_200,
                    8,
                ),
            )
            conn.commit()

            assert migrate(conn) == ["0002_oms.sql"]
            assert migrate(conn) == []

            run = conn.execute(
                "SELECT manifest_sha256 FROM runs WHERE run_id = %s", ("legacy-run",)
            ).fetchone()
            assert run == ("a" * 64,)
            intents = conn.execute(
                "SELECT client_order_id, state, filled_lots, remaining_lots "
                "FROM intents ORDER BY client_order_id"
            ).fetchall()
            assert intents == [
                ("filled-order", "filled", 2, 0),
                ("partial-order", "partially_filled", 1, 2),
            ]
            fills = conn.execute(
                "SELECT execution_id, client_order_id, lots, price_ticks, broker_sequence, venue, account_id "
                "FROM fills ORDER BY execution_id"
            ).fetchall()
            assert fills == [
                ("full-fill", "filled-order", 2, 5_200, 8, "legacy", "legacy"),
                ("partial-fill", "partial-order", 1, 21_500, 7, "legacy", "legacy"),
            ]
        finally:
            conn.rollback()
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
            conn.commit()
