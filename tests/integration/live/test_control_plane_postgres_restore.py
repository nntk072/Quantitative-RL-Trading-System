"""Opt-in PostgreSQL backup/restore test using two disposable loopback databases."""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
import shutil
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: E402

from live.control_plane.migration_runner import migrate  # noqa: E402
from live.control_plane.repository import IntentStore, LeaseError, LeaseStore, Outbox  # noqa: E402


def _literal_loopback_conninfo(conninfo: str) -> bool:
    """Accept only conninfo whose supplied host fields are literal loopback IPs."""
    try:
        options = conninfo_to_dict(conninfo)
        hosts: list[str] = []
        for field in ("host", "hostaddr"):
            value = options.get(field)
            if isinstance(value, str):
                hosts.extend(part for part in value.split(",") if part)
        if not hosts:
            return False
        return all(ipaddress.ip_address(host).is_loopback for host in hosts)
    except (ValueError, TypeError):
        return False


@pytest.mark.parametrize(
    ("conninfo", "accepted"),
    [
        ("host=localhost dbname=postgres", False),
        ("host=db.example.invalid dbname=postgres", False),
        ("host=192.0.2.10 dbname=postgres", False),
        ("host=127.0.0.1 dbname=postgres", True),
        ("host='::1' dbname=postgres", True),
        ("hostaddr=127.0.0.1 dbname=postgres", True),
        ("host='::1' hostaddr=192.0.2.10 dbname=postgres", False),
        ("host=localhost hostaddr=127.0.0.1 dbname=postgres", False),
    ],
)
def test_restore_admin_conninfo_requires_literal_loopback_ips(
    conninfo: str, accepted: bool
) -> None:
    assert _literal_loopback_conninfo(conninfo) is accepted


@pytest.fixture
def disposable_restore_databases(tmp_path: Any) -> Iterator[tuple[str, str]]:
    """Create and clean two uniquely named databases on an explicitly enabled loopback server."""
    if os.environ.get("QRL_ENABLE_LOCAL_POSTGRES_RESTORE") != "1":
        pytest.skip("set QRL_ENABLE_LOCAL_POSTGRES_RESTORE=1 to opt in to local database creation")
    admin_dsn = os.environ.get("QRL_LOCAL_POSTGRES_ADMIN_DSN")
    if not admin_dsn:
        pytest.skip("QRL_LOCAL_POSTGRES_ADMIN_DSN is required for the opt-in restore test")
    if not _literal_loopback_conninfo(admin_dsn):
        pytest.fail("admin DSN must name only literal loopback IPs in host and hostaddr")
    if not shutil.which("pg_dump") or not shutil.which("pg_restore"):
        pytest.skip("pg_dump and pg_restore are required for the restore exercise")

    source_name = f"qrl_test_{uuid4().hex}"
    restored_name = f"qrl_test_{uuid4().hex}"
    created: list[str] = []
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        can_create = admin.execute(
            "SELECT rolcreatedb FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
        if can_create is None or not can_create[0]:
            pytest.skip("local PostgreSQL role lacks CREATEDB")
        try:
            for name in (source_name, restored_name):
                admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
                created.append(name)
            source_dsn = make_conninfo(admin_dsn, dbname=source_name)
            restored_dsn = make_conninfo(admin_dsn, dbname=restored_name)
            yield source_dsn, restored_dsn
        finally:
            for name in reversed(created):
                admin.execute(
                    sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
                )


def test_postgres_restore_preserves_fencing_and_idempotency(
    disposable_restore_databases: tuple[str, str], tmp_path: Any
) -> None:
    """A restored OMS database retains lease fencing and unique retry behavior."""
    source_dsn, restored_dsn = disposable_restore_databases
    now = dt.datetime.now(dt.UTC)
    with psycopg.connect(source_dsn) as source:
        migrate(source)
        source.execute(
            "INSERT INTO runs (run_id, manifest_sha256) VALUES ('restore-run', %s)",
            ("b" * 64,),
        )
        leases = LeaseStore(source)
        first = leases.acquire("restore-lease", "before-backup", now, now + dt.timedelta(minutes=1))
        intents = IntentStore(source)
        assert intents.record("restore-order", "restore-run", "MES", "buy", "market", 1, None)
        outbox = Outbox(source)
        assert outbox.enqueue("restore-event", "orders", {"id": "restore-order"})
        source.commit()

    backup = tmp_path / "oms.pgdump"
    subprocess.run(
        [
            "pg_dump",
            "--format=custom",
            "--no-owner",
            "--no-acl",
            f"--dbname={source_dsn}",
            "--file",
            str(backup),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["pg_restore", "--no-owner", "--no-acl", f"--dbname={restored_dsn}", str(backup)],
        check=True,
        capture_output=True,
        text=True,
    )

    with psycopg.connect(restored_dsn) as restored:
        row = restored.execute(
            "SELECT owner_id, fencing_token FROM control_leases WHERE lease_name = %s",
            (first.lease_name,),
        ).fetchone()
        assert row == (first.owner_id, first.fencing_token)
        restored_leases = LeaseStore(restored)
        with pytest.raises(LeaseError):
            restored_leases.acquire(
                first.lease_name,
                "still-held",
                now,
                now + dt.timedelta(minutes=2),
            )
        restored.rollback()

        expired = now + dt.timedelta(minutes=2)
        second = restored_leases.acquire(
            first.lease_name,
            "after-restore",
            expired,
            expired + dt.timedelta(minutes=1),
        )
        assert second.fencing_token > first.fencing_token
        with pytest.raises(LeaseError, match="stale or expired"), restored.cursor() as cursor:
            LeaseStore.lock_for_write(cursor, first)
        restored.rollback()
        assert not IntentStore(restored).record(
            "restore-order", "restore-run", "MES", "buy", "market", 1, None
        )
        assert not Outbox(restored).enqueue("restore-event", "orders", {"id": "restore-order"})


def test_postgres_restore_preserves_oms_lifecycle_and_fail_closed_readiness(
    disposable_restore_databases: tuple[str, str], tmp_path: Any
) -> None:
    """Restore scoped OMS history, fill accounting, risk cents, and a blocking latch."""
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

    source_dsn, restored_dsn = disposable_restore_databases
    now_ns = int(dt.datetime.now(dt.UTC).timestamp() * 1_000_000_000)
    now = dt.datetime.fromtimestamp(now_ns / 1_000_000_000, dt.UTC)
    scope = BrokerScope("restore-venue", "restore-account")
    with psycopg.connect(source_dsn) as source:
        migrate(source)
        source.execute(
            "INSERT INTO runs (run_id, manifest_sha256) VALUES ('oms-restore-run', %s)",
            ("e" * 64,),
        )
        lease = LeaseStore(source).acquire(
            DurableOMS.lease_name(scope), "restore-owner", now, now + dt.timedelta(minutes=5)
        )
        oms = DurableOMS(source, scope, lease)
        complete = frozenset(SnapshotPart)
        startup = BrokerSnapshot(
            "restore-startup",
            scope,
            now_ns,
            now_ns,
            complete,
            account=AccountSnapshot(25_000, 25_000, now_ns, now_ns, scope),
            protection_verified=True,
        )
        assert oms.reconcile(startup, now_ns=now_ns, max_age_ns=60_000_000_000).clean
        assert oms.entry_ready()

        intent = OrderIntent(
            "restore-client-order",
            "MES",
            Side.BUY,
            OrderKind.MARKET,
            3,
            None,
            now_ns,
            scope=scope,
            strategy_id="restore-strategy",
        )
        assert (
            oms.record_intent(
                intent,
                "oms-restore-run",
                reserved_risk_cents=725,
                max_total_risk_cents=2_000,
            ).intent.client_order_id
            == "restore-client-order"
        )
        dispatched = oms.dispatch(
            "restore-client-order", "restore-submit-1", lambda _intent: "restore-broker-order"
        )
        assert dispatched.broker_order_id == "restore-broker-order"
        accepted = BrokerOrderReport(
            "restore-broker-order",
            "restore-client-order",
            "accepted",
            "",
            now_ns,
            now_ns,
            1,
            scope,
            filled_lots=0,
        )
        assert oms.apply_report(accepted)
        fill = Execution(
            "restore-execution-1",
            "restore-broker-order",
            "restore-client-order",
            Side.BUY,
            1,
            5_125,
            now_ns,
            now_ns,
            2,
            scope,
            "MES",
        )
        assert oms.apply_execution(fill)
        partial = BrokerOrderReport(
            "restore-broker-order",
            "restore-client-order",
            "partially_filled",
            "",
            now_ns,
            now_ns,
            2,
            scope,
            filled_lots=1,
        )
        snapshot = BrokerSnapshot(
            "restore-clean-reconciliation",
            scope,
            now_ns,
            now_ns,
            complete,
            account=AccountSnapshot(25_000, 25_000, now_ns, now_ns, scope),
            positions=(PositionSnapshot("MES", 1, now_ns, now_ns, scope),),
            open_orders=(partial,),
            executions=(fill,),
            protection_verified=True,
            execution_final_through_ns=now_ns,
        )
        assert oms.reconcile(snapshot, now_ns=now_ns, max_age_ns=60_000_000_000).clean
        oms.latch_risk("daily_loss", equity_cents=19_900, floor_cents=20_000)
        assert not oms.entry_ready()
        with source.cursor() as cursor:
            cursor.execute(
                "SELECT event_id FROM oms_order_events WHERE venue = %s AND account_id = %s"
                " ORDER BY event_id",
                (scope.venue, scope.account_id),
            )
            event_ids_before = [row[0] for row in cursor.fetchall()]
            cursor.execute(
                "SELECT reconciliation_id, event_id_watermark, clean FROM oms_reconciliations"
                " WHERE venue = %s AND account_id = %s ORDER BY reconciliation_id",
                (scope.venue, scope.account_id),
            )
            reconciliations_before = cursor.fetchall()
        source.commit()

    backup = tmp_path / "oms-lifecycle.pgdump"
    subprocess.run(
        [
            "pg_dump",
            "--format=custom",
            "--no-owner",
            "--no-acl",
            f"--dbname={source_dsn}",
            "--file",
            str(backup),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["pg_restore", "--no-owner", "--no-acl", f"--dbname={restored_dsn}", str(backup)],
        check=True,
        capture_output=True,
        text=True,
    )

    with psycopg.connect(restored_dsn) as restored:
        restored_oms = DurableOMS(restored, scope, lease)
        orders, positions = restored_oms.load()
        order = orders["restore-client-order"]
        assert order.broker_order_id == "restore-broker-order"
        assert (order.intent.lots, order.filled_lots, order.state.value) == (
            3,
            1,
            "partially_filled",
        )
        assert positions == {"MES": 1}
        assert restored_oms.outstanding_risk_cents() == 725
        assert not restored_oms.entry_ready()
        with restored.cursor() as cursor:
            cursor.execute(
                "SELECT execution_id, client_order_id, lots, price_ticks FROM fills"
                " WHERE venue = %s AND account_id = %s",
                (scope.venue, scope.account_id),
            )
            assert cursor.fetchall() == [("restore-execution-1", "restore-client-order", 1, 5_125)]
            cursor.execute(
                "SELECT submission_id, client_order_id, operation, fencing_token"
                " FROM oms_submissions WHERE venue = %s AND account_id = %s",
                (scope.venue, scope.account_id),
            )
            assert cursor.fetchall() == [
                ("restore-submit-1", "restore-client-order", "submit", lease.fencing_token)
            ]
            cursor.execute(
                "SELECT event_id FROM oms_order_events WHERE venue = %s AND account_id = %s"
                " ORDER BY event_id",
                (scope.venue, scope.account_id),
            )
            assert [row[0] for row in cursor.fetchall()] == event_ids_before
            cursor.execute(
                "SELECT reconciliation_id, event_id_watermark, clean FROM oms_reconciliations"
                " WHERE venue = %s AND account_id = %s ORDER BY reconciliation_id",
                (scope.venue, scope.account_id),
            )
            assert cursor.fetchall() == reconciliations_before
            cursor.execute(
                "SELECT kind, source_event_id FROM oms_risk_latches"
                " WHERE venue = %s AND account_id = %s",
                (scope.venue, scope.account_id),
            )
            assert cursor.fetchone() == ("daily_loss", event_ids_before[-1])
            cursor.execute(
                "SELECT risk_cents FROM oms_reservations"
                " WHERE venue = %s AND account_id = %s AND client_order_id = %s",
                (scope.venue, scope.account_id, "restore-client-order"),
            )
            assert cursor.fetchone() == (725,)


def test_postgres_concurrent_intent_and_outbox_retries_are_idempotent(
    disposable_restore_databases: tuple[str, str],
) -> None:
    """Independent writers racing the same IDs persist each intent and event once."""
    _source_dsn, restored_dsn = disposable_restore_databases
    with psycopg.connect(restored_dsn) as setup:
        migrate(setup)
        setup.execute(
            "INSERT INTO runs (run_id, manifest_sha256) VALUES ('retry-run', %s)", ("c" * 64,)
        )
        setup.commit()

    connections = [psycopg.connect(restored_dsn), psycopg.connect(restored_dsn)]
    barrier = Barrier(len(connections))
    try:

        def retry(_index: int) -> tuple[bool, bool]:
            connection = connections[_index]
            barrier.wait()
            intent_created = IntentStore(connection).record(
                "racing-order", "retry-run", "MES", "buy", "market", 1, None
            )
            event_created = Outbox(connection).enqueue(
                "racing-event", "orders", {"order_id": "racing-order"}
            )
            return intent_created, event_created

        with ThreadPoolExecutor(max_workers=len(connections)) as pool:
            results = list(pool.map(retry, range(len(connections))))
        assert sum(intent for intent, _event in results) == 1
        assert sum(event for _intent, event in results) == 1
        with psycopg.connect(restored_dsn) as verify:
            assert verify.execute(
                "SELECT COUNT(*) FROM intents WHERE client_order_id = 'racing-order'"
            ).fetchone() == (1,)
            assert verify.execute(
                "SELECT COUNT(*) FROM outbox WHERE dedupe_key = 'racing-event'"
            ).fetchone() == (1,)
    finally:
        for connection in connections:
            connection.close()


def test_postgres_oms_intent_rolls_back_when_outbox_insert_fails(
    disposable_restore_databases: tuple[str, str],
) -> None:
    """A failure on the final outbox write leaves no intent, event, or reservation behind."""
    from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side
    from live.control_plane.oms import DurableOMS

    _source_dsn, restored_dsn = disposable_restore_databases
    now = dt.datetime.now(dt.UTC)
    scope = BrokerScope("restore-test", "atomicity-test")
    intent = OrderIntent(
        "atomic-order",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        int(now.timestamp() * 1_000_000_000),
        scope=scope,
        strategy_id="restore-test",
    )
    with psycopg.connect(restored_dsn) as conn:
        migrate(conn)
        conn.execute(
            "INSERT INTO runs (run_id, manifest_sha256) VALUES ('atomic-run', %s)", ("d" * 64,)
        )
        conn.commit()
        lease = LeaseStore(conn).acquire(
            DurableOMS.lease_name(scope), "atomic-owner", now, now + dt.timedelta(minutes=1)
        )
        conn.execute(
            "CREATE FUNCTION fail_test_oms_outbox() RETURNS trigger LANGUAGE plpgsql AS $$"
            "BEGIN RAISE EXCEPTION 'injected test outbox failure'; END; $$"
        )
        conn.execute(
            "CREATE TRIGGER fail_test_oms_outbox BEFORE INSERT ON outbox "
            "FOR EACH ROW WHEN (NEW.topic = 'oms.intent') "
            "EXECUTE FUNCTION fail_test_oms_outbox()"
        )
        conn.commit()
        oms = DurableOMS(conn, scope, lease)
        with pytest.raises(psycopg.Error, match="injected test outbox failure"):
            oms.record_intent(
                intent,
                "atomic-run",
                reserved_risk_cents=250,
                max_total_risk_cents=1000,
            )
        counts = {
            table: conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE client_order_id = %s", ("atomic-order",)
            ).fetchone()[0]
            for table in ("intents", "oms_reservations", "oms_order_events")
        }
        outbox_count = conn.execute(
            "SELECT COUNT(*) FROM outbox WHERE topic = 'oms.intent'"
        ).fetchone()[0]
        assert counts == {"intents": 0, "oms_reservations": 0, "oms_order_events": 0}
        assert outbox_count == 0
