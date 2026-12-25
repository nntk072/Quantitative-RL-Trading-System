"""Unit tests for the control plane: migration runner and repositories over a fake DB-API connection.

No PostgreSQL server is used. The fake connection records every statement and parameter tuple and
returns scripted row counts and fetch results, so each repository branch is exercised without a
database. The SQL text itself is checked only for the key clauses the idempotency rules depend on.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from live.contract.event_log import payload_hash
from live.contract.orders import OrderError, OrderRecord, OrderState
from live.contract.value_objects import (
    BrokerScope,
    CfdAdmissionBinding,
    Execution,
    FuturesAdmissionBinding,
    OrderIntent,
    OrderKind,
    Side,
)
from live.control_plane import migration_runner
from live.control_plane.migration_runner import MigrationError, discover, migrate
from live.control_plane.oms import DurableOMS
from live.control_plane.repository import (
    FillStore,
    IntentStore,
    Lease,
    LeaseError,
    LeaseStore,
    Outbox,
)

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
LATER = datetime(2026, 1, 1, 12, 5, tzinfo=UTC)


class _FakeCursor:
    """Cursor that records statements and reports the connection's scripted results."""

    def __init__(self, connection: _FakeConnection) -> None:
        self._connection = connection

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    @property
    def rowcount(self) -> int:
        """Return the scripted row count of the last write."""
        return self._connection.rowcount

    def execute(self, sql: str, params: tuple[object, ...] | None = None) -> None:
        """Record one statement and its parameters."""
        self._connection.statements.append((sql, params))

    def fetchone(self) -> tuple[object, ...] | None:
        """Return the scripted single row."""
        return self._connection.fetch_one

    def fetchall(self) -> list[tuple[object, ...]]:
        """Return the scripted rows."""
        return self._connection.fetch_all


class _FakeConnection:
    """DB-API-shaped connection with scripted results and a commit counter."""

    def __init__(
        self,
        *,
        rowcount: int = 1,
        fetch_one: tuple[object, ...] | None = None,
        fetch_all: list[tuple[object, ...]] | None = None,
    ) -> None:
        self.statements: list[tuple[str, tuple[object, ...] | None]] = []
        self.rowcount = rowcount
        self.fetch_one = fetch_one
        self.fetch_all: list[tuple[object, ...]] = fetch_all or []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _FakeCursor:
        """Return a cursor bound to this connection."""
        return _FakeCursor(self)

    def commit(self) -> None:
        """Count one commit."""
        self.commits += 1

    def rollback(self) -> None:
        """Count one rollback."""
        self.rollbacks += 1


def _sha(text: str) -> str:
    """Return the SHA-256 hex digest the runner stores for a migration body."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_migrations(directory: Path, files: dict[str, str]) -> None:
    """Write migration files into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (directory / name).write_text(body, encoding="utf-8")


# --- migration runner ------------------------------------------------------------------------


def test_discover_returns_sorted_names_with_digests(tmp_path: Path) -> None:
    """Migrations are returned in name order with their SHA-256 digests and bodies."""
    _write_migrations(
        tmp_path,
        {
            "0002_add_b.sql": "CREATE TABLE b (y INTEGER);",
            "0001_create_a.sql": "CREATE TABLE a (x INTEGER);",
            "notes.sql": "ignored",
            "README.md": "ignored",
        },
    )
    assert discover(tmp_path) == [
        ("0001_create_a.sql", _sha("CREATE TABLE a (x INTEGER);"), "CREATE TABLE a (x INTEGER);"),
        ("0002_add_b.sql", _sha("CREATE TABLE b (y INTEGER);"), "CREATE TABLE b (y INTEGER);"),
    ]


def test_discover_refuses_a_gap_in_numbering(tmp_path: Path) -> None:
    """A missing number makes the next file out of sequence."""
    _write_migrations(tmp_path, {"0001_a.sql": "x", "0003_c.sql": "y"})
    with pytest.raises(MigrationError, match="0003_c.sql is out of sequence"):
        discover(tmp_path)


def test_discover_refuses_numbering_that_does_not_start_at_one(tmp_path: Path) -> None:
    """The first migration must be 0001."""
    _write_migrations(tmp_path, {"0002_only.sql": "x"})
    with pytest.raises(MigrationError, match="0002_only.sql is out of sequence"):
        discover(tmp_path)


def test_discover_default_directory_starts_with_initial_schema() -> None:
    """The shipped migrations directory begins with the initial schema file."""
    migrations = discover()
    names = [name for name, _digest, _sql in migrations]
    assert names[0] == "0001_init.sql"
    assert migration_runner.MIGRATIONS_DIR.name == "migrations"
    oms_sql = next(sql for name, _digest, sql in migrations if name == "0002_oms.sql")
    assert "event_id_watermark BIGINT NOT NULL" in oms_sql


def test_migrate_applies_pending_migrations_in_order_and_records_each(tmp_path: Path) -> None:
    """On an empty ledger every migration runs and is recorded, in one committed transaction."""
    first, second = "CREATE TABLE a (x INTEGER);", "CREATE TABLE b (y INTEGER);"
    _write_migrations(tmp_path, {"0001_create_a.sql": first, "0002_add_b.sql": second})
    connection = _FakeConnection(fetch_all=[])
    applied = migrate(connection, tmp_path)
    assert applied == ["0001_create_a.sql", "0002_add_b.sql"]
    assert connection.commits == 1
    assert "pg_advisory_xact_lock" in connection.statements[0][0]
    statements = connection.statements[1:]
    sql_seen = [sql for sql, _params in statements]
    assert sql_seen[0].startswith("CREATE TABLE IF NOT EXISTS schema_migrations")
    assert sql_seen[1] == "SELECT name, sha256 FROM schema_migrations"
    assert statements[2] == (first, None)
    assert statements[3] == (
        "INSERT INTO schema_migrations (name, sha256) VALUES (%s, %s)",
        ("0001_create_a.sql", _sha(first)),
    )
    assert statements[4] == (second, None)
    assert statements[5][1] == ("0002_add_b.sql", _sha(second))


def test_migrate_skips_recorded_migration_with_matching_digest(tmp_path: Path) -> None:
    """A migration already recorded with the same digest is not run again."""
    first, second = "CREATE TABLE a (x INTEGER);", "CREATE TABLE b (y INTEGER);"
    _write_migrations(tmp_path, {"0001_create_a.sql": first, "0002_add_b.sql": second})
    connection = _FakeConnection(fetch_all=[("0001_create_a.sql", _sha(first))])
    assert migrate(connection, tmp_path) == ["0002_add_b.sql"]
    executed = [sql for sql, _params in connection.statements]
    assert first not in executed
    assert second in executed


def test_migrate_refuses_an_applied_migration_whose_file_changed(tmp_path: Path) -> None:
    """A recorded digest that no longer matches the file stops the run before any commit."""
    _write_migrations(tmp_path, {"0001_create_a.sql": "CREATE TABLE a (x INTEGER);"})
    connection = _FakeConnection(fetch_all=[("0001_create_a.sql", "0" * 64)])
    with pytest.raises(MigrationError, match="0001_create_a.sql changed after it was applied"):
        migrate(connection, tmp_path)
    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_migrate_with_nothing_pending_applies_nothing_and_commits(tmp_path: Path) -> None:
    """When every migration is recorded the call returns an empty list and still commits."""
    body = "CREATE TABLE a (x INTEGER);"
    _write_migrations(tmp_path, {"0001_create_a.sql": body})
    connection = _FakeConnection(fetch_all=[("0001_create_a.sql", _sha(body))])
    assert migrate(connection, tmp_path) == []
    assert connection.commits == 1


# --- lease store -----------------------------------------------------------------------------


def test_acquire_returns_lease_with_fencing_token() -> None:
    """A granted lease carries the token the database returned."""
    connection = _FakeConnection(fetch_one=(3,))
    lease = LeaseStore(connection).acquire("ctl", "owner-a", NOW, LATER)
    assert lease == Lease("ctl", "owner-a", 3)
    assert "ON CONFLICT (lease_name) DO UPDATE" in connection.statements[0][0]
    assert connection.statements[0][1] == ("ctl", "owner-a", LATER, NOW)
    assert connection.commits == 1


def test_acquire_refused_while_another_owner_holds_the_lease() -> None:
    """No row returned means another owner's unexpired lease blocked the takeover."""
    connection = _FakeConnection(fetch_one=None)
    with pytest.raises(LeaseError, match="held by another owner"):
        LeaseStore(connection).acquire("ctl", "owner-b", NOW, LATER)


def test_renew_extends_a_lease_held_with_the_current_token() -> None:
    """Renewal with the current token updates exactly one row and commits."""
    connection = _FakeConnection(rowcount=1)
    LeaseStore(connection).renew(Lease("ctl", "owner-a", 3), NOW, LATER)
    assert connection.statements[0][1] == (LATER, "ctl", "owner-a", 3, NOW)
    assert connection.commits == 1


def test_renew_refused_for_a_stale_or_expired_lease() -> None:
    """Renewal that updates no row means the token is stale or the lease expired."""
    connection = _FakeConnection(rowcount=0)
    with pytest.raises(LeaseError, match="cannot be renewed with token 3"):
        LeaseStore(connection).renew(Lease("ctl", "owner-a", 3), NOW, LATER)


def test_check_passes_for_the_current_holder() -> None:
    """A write with the current token is allowed."""
    connection = _FakeConnection(fetch_one=(1,))
    LeaseStore(connection).check(Lease("ctl", "owner-a", 3), NOW)
    assert connection.statements[0][1] == ("ctl", "owner-a", 3, NOW)


def test_check_refuses_a_stale_fencing_token() -> None:
    """A write from a superseded holder is refused."""
    connection = _FakeConnection(fetch_one=None)
    with pytest.raises(LeaseError, match="fencing token 2 is stale"):
        LeaseStore(connection).check(Lease("ctl", "owner-a", 2), NOW)


# --- intent, fill and outbox stores ----------------------------------------------------------


def test_intent_record_reports_new_versus_replayed() -> None:
    """A new intent is inserted once; a replayed client order id inserts nothing."""
    inserted = _FakeConnection(rowcount=1)
    assert IntentStore(inserted).record("c1", "run-1", "US100", "buy", "market", 2, None) is True
    sql, params = inserted.statements[0]
    assert "ON CONFLICT DO NOTHING" in sql
    assert params == ("c1", "run-1", "US100", "buy", "market", 2, None)
    assert inserted.commits == 1
    replayed = _FakeConnection(rowcount=0)
    assert IntentStore(replayed).record("c1", "run-1", "US100", "buy", "limit", 1, 99) is False


def test_intent_set_state_updates_and_commits() -> None:
    """Changing an intent's state updates that intent and commits."""
    connection = _FakeConnection()
    IntentStore(connection).set_state("c1", "filled")
    assert connection.statements[0][1] == ("filled", "c1")
    assert connection.commits == 1


def test_fill_record_stores_each_execution_once() -> None:
    """A new execution is stored; a replayed execution id is ignored."""
    new = _FakeConnection(rowcount=1)
    assert FillStore(new).record("E1", "c1", 1, 105, 7) is True
    assert "ON CONFLICT (venue, account_id, execution_id) DO NOTHING" in new.statements[0][0]
    assert new.statements[0][1] == ("E1", "c1", 1, 105, 7)
    replay = _FakeConnection(rowcount=0)
    assert FillStore(replay).record("E1", "c1", 1, 105, 7) is False


def test_outbox_enqueue_dedupes_and_serialises_payload_sorted() -> None:
    """Enqueue stores the sorted JSON payload once per dedupe key."""
    queued = _FakeConnection(rowcount=1)
    assert Outbox(queued).enqueue("k1", "orders", {"b": 2, "a": 1}) is True
    assert queued.statements[0][1] == ("k1", "orders", '{"a": 1, "b": 2}')
    repeated = _FakeConnection(rowcount=0)
    assert Outbox(repeated).enqueue("k1", "orders", {"a": 1}) is False


def test_outbox_pending_returns_typed_rows_in_queue_order() -> None:
    """Pending events come back as (id, topic, dedupe key, payload) tuples."""
    connection = _FakeConnection(fetch_all=[(7, "orders", "k7", {"x": 1})])
    assert Outbox(connection).pending(5) == [(7, "orders", "k7", {"x": 1})]
    assert connection.statements[0][1] == (5,)
    assert "ORDER BY id LIMIT %s" in connection.statements[0][0]


def test_outbox_mark_sent_updates_the_row_and_commits() -> None:
    """Marking an event sent updates its status and commits."""
    connection = _FakeConnection()
    Outbox(connection).mark_sent(7)
    assert connection.statements[0] == (
        "UPDATE outbox SET status = 'sent' WHERE id = %s",
        (7,),
    )
    assert connection.commits == 1


class _ScriptedOmsCursor(_FakeCursor):
    def __init__(self, connection: _ScriptedOmsConnection) -> None:
        super().__init__(connection)
        self.scripted = connection

    def execute(self, sql: str, params: tuple[object, ...] | None = None) -> None:
        super().execute(sql, params)
        if self.scripted.fail_outbox and sql.startswith("INSERT INTO outbox"):
            raise ConnectionError("outbox unavailable")

    def fetchone(self) -> tuple[object, ...] | None:
        return self.scripted.rows.popleft()


class _ScriptedOmsConnection(_FakeConnection):
    closed = False
    autocommit = False
    info = SimpleNamespace(transaction_status=SimpleNamespace(name="IDLE"))

    def __init__(self, *rows: tuple[object, ...] | None, fail_outbox: bool = False) -> None:
        super().__init__()
        self.rows = deque(rows)
        self.fail_outbox = fail_outbox

    def cursor(self) -> _ScriptedOmsCursor:
        return _ScriptedOmsCursor(self)


def test_oms_rejects_stale_owner_before_state_writes() -> None:
    scope = BrokerScope("venue", "acct")
    connection = _ScriptedOmsConnection(None)
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "old", 1))
    with pytest.raises(LeaseError, match="stale or expired"):
        oms.disable_entries()
    assert len(connection.statements) == 1
    assert "FOR UPDATE" in connection.statements[0][0]
    assert connection.commits == 0
    assert connection.rollbacks == 1


@pytest.mark.parametrize("fail_outbox", [False, True])
def test_oms_fill_order_event_and_outbox_share_commit_boundary(fail_outbox: bool) -> None:
    scope = BrokerScope("venue", "acct")
    intent = OrderIntent("i", "MES", Side.BUY, OrderKind.MARKET, 2, None, 1, scope=scope)
    fill = Execution("e", "b", "i", Side.BUY, 1, 100, 2, 2, 1, scope, "MES")
    connection = _ScriptedOmsConnection(
        (1,),
        (asdict(intent), "sent", "b", 0, 0, -1),
        None,
        ("i",),
        (21,),
        fail_outbox=fail_outbox,
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))
    if fail_outbox:
        with pytest.raises(ConnectionError, match="outbox unavailable"):
            oms.apply_execution(fill)
    else:
        assert oms.apply_execution(fill)
    writes = [sql.split()[0:3] for sql, _ in connection.statements if not sql.startswith("SELECT")]
    assert writes == [
        ["INSERT", "INTO", "fills"],
        ["UPDATE", "intents", "SET"],
        ["INSERT", "INTO", "oms_order_events"],
        ["INSERT", "INTO", "outbox"],
    ]
    assert connection.commits == int(not fail_outbox)
    assert connection.rollbacks == int(fail_outbox)


@pytest.mark.parametrize("state", [OrderState.CANCELED, OrderState.EXPIRED, OrderState.FILLED])
def test_oms_replacement_rejects_terminal_order_without_finality_snapshot(
    state: OrderState,
) -> None:
    scope = BrokerScope("venue", "acct")
    predecessor = OrderIntent("old", "MES", Side.BUY, OrderKind.LIMIT, 1, 100, 1, scope=scope)
    intent = OrderIntent(
        "new",
        "MES",
        Side.BUY,
        OrderKind.LIMIT,
        1,
        100,
        2,
        scope=scope,
        replaces_order_id="old",
    )
    order = OrderRecord(intent)
    connection = _ScriptedOmsConnection(
        (asdict(predecessor), state.value, "broker-old", 0, 0, -1), (False,)
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    assert not oms._can_replace(connection.cursor(), order)
    if state in {OrderState.CANCELED, OrderState.EXPIRED}:
        sql = connection.statements[-1][0]
        assert "oms_reconciliations" in sql and "oms_order_events" in sql
        assert "execution_final_through_ns" in sql and "late.kind = 'execution'" in sql
        assert "late.event_id > rec.event_id_watermark" in sql


def test_oms_replacement_cannot_reissue_predecessor_fills() -> None:
    scope = BrokerScope("venue", "acct")
    predecessor = OrderIntent("old", "MES", Side.BUY, OrderKind.LIMIT, 2, 100, 1, scope=scope)
    intent = OrderIntent(
        "new",
        "MES",
        Side.BUY,
        OrderKind.LIMIT,
        2,
        100,
        2,
        scope=scope,
        replaces_order_id="old",
    )
    connection = _ScriptedOmsConnection((asdict(predecessor), "canceled", "broker-old", 1, 0, 3))
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    assert not oms._can_replace(connection.cursor(), OrderRecord(intent))


def test_oms_entry_readiness_requires_reconciliation_after_order_events() -> None:
    scope = BrokerScope("venue", "acct")
    lease = Lease(DurableOMS.lease_name(scope), "owner", 1)
    blocked = _ScriptedOmsConnection(None, (False,))
    oms = DurableOMS(blocked, scope, lease)
    with blocked.cursor() as cursor:
        assert not oms._ready(cursor)
    readiness_sql = blocked.statements[1][0]
    assert "newer.kind IN ('order_status', 'execution')" in readiness_sql
    assert "newer.event_id > r.event_id_watermark" in readiness_sql

    clean = _ScriptedOmsConnection(None, (True,), None)
    with clean.cursor() as cursor:
        assert DurableOMS(clean, scope, lease)._ready(cursor)
    assert "newer.kind IN ('order_status', 'execution')" in clean.statements[1][0]


def test_oms_outstanding_risk_keeps_canceled_order_until_finality_snapshot() -> None:
    scope = BrokerScope("venue", "acct")
    connection = _ScriptedOmsConnection((1,), (300,))
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    assert oms.outstanding_risk_cents() == 300
    sql = connection.statements[-1][0]
    assert "rec.event_id_watermark > e.event_id" in sql
    assert "oms_reconciliations" in sql and "oms_order_events" in sql


def test_canceled_snapshot_requires_broker_execution_finality_watermark() -> None:
    from live.contract.reconcile import BrokerSnapshot, SnapshotPart
    from live.contract.value_objects import AccountSnapshot, BrokerOrderReport

    scope = BrokerScope("venue", "acct")
    report = BrokerOrderReport(
        "broker-1", "order-1", "canceled", "", 80, 90, 2, scope, filled_lots=0
    )
    snapshot = BrokerSnapshot(
        "snapshot-1",
        scope,
        1,
        100,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, 100, 100, scope),
        completed_orders=(report,),
        protection_verified=True,
    )

    assert "execution_finality" in snapshot.coverage_errors(scope, 50)
    assert not replace(snapshot, execution_final_through_ns=100).coverage_errors(scope, 50)


def test_oms_rejects_bound_futures_intent_when_latest_reconciliation_is_not_clean() -> None:
    scope = BrokerScope("venue", "acct")
    intent = OrderIntent(
        "futures-order",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        150,
        scope=scope,
        strategy_id="registered-strategy",
    )
    binding = FuturesAdmissionBinding(
        policy_identity_sha256="a" * 64,
        instrument_mapping_sha256="b" * 64,
        risk_state_id="snapshot-1",
        risk_state_version=3,
        reconciliation_request_id="snapshot-1",
        snapshot_as_of_ns=140,
        account_observed_at_ns=139,
        account_equity_cents=100_000,
        decision_ns=150,
    )
    connection = _ScriptedOmsConnection(
        (1,),
        None,
        ("snapshot-1", False, 1, 140, 160, "acct", 100_000, 139),
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    with pytest.raises(OrderError, match="current clean reconciliation"):
        oms.record_intent(
            intent,
            "run-1",
            reserved_risk_cents=800,
            max_total_risk_cents=5_000,
            admission_binding=binding,
        )

    assert not any(sql.startswith("INSERT INTO intents") for sql, _ in connection.statements)
    assert "FOR SHARE" in connection.statements[2][0]
    assert connection.commits == 0
    assert connection.rollbacks == 1


@pytest.mark.parametrize(
    ("risk_state_version", "event_watermark", "latest_event_id"),
    [(2, 3, 3), (3, 3, 4)],
)
def test_oms_rejects_futures_intent_with_stale_risk_state_cursor(
    risk_state_version: int, event_watermark: int, latest_event_id: int
) -> None:
    scope = BrokerScope("venue", "acct")
    binding = FuturesAdmissionBinding(
        policy_identity_sha256="a" * 64,
        instrument_mapping_sha256="b" * 64,
        risk_state_id="snapshot-1",
        risk_state_version=risk_state_version,
        reconciliation_request_id="snapshot-1",
        snapshot_as_of_ns=140,
        account_observed_at_ns=139,
        account_equity_cents=100_000,
        decision_ns=150,
    )
    connection = _ScriptedOmsConnection(
        ("snapshot-1", True, 1, 140, 160, "acct", 100_000, 139, event_watermark, latest_event_id),
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    with pytest.raises(OrderError, match="current clean reconciliation"):
        oms._validate_futures_admission_binding(connection.cursor(), binding)

    assert len(connection.statements) == 1
    assert "event_id_watermark" in connection.statements[0][0]
    assert "FOR SHARE" in connection.statements[0][0]


def test_futures_admission_binding_rejects_evidence_from_after_the_decision() -> None:
    with pytest.raises(ValueError, match="cannot be newer than its decision"):
        FuturesAdmissionBinding(
            policy_identity_sha256="a" * 64,
            instrument_mapping_sha256="b" * 64,
            risk_state_id="snapshot-1",
            risk_state_version=3,
            reconciliation_request_id="snapshot-1",
            snapshot_as_of_ns=151,
            account_observed_at_ns=139,
            account_equity_cents=100_000,
            decision_ns=150,
        )


def test_oms_requires_current_snapshot_for_cfd_admission_binding() -> None:
    scope = BrokerScope("mt5_terminal", "acct")
    binding = CfdAdmissionBinding(
        policy_id="ftmo-test-v1",
        policy_identity_sha256="c" * 64,
        state_cursor=3,
        reconciliation_request_id="snapshot-cfd-1",
        snapshot_as_of_ns=140,
        account_balance_cents=100_000,
        account_equity_cents=99_000,
        account_observed_at_ns=139,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=100_000,
        daily_equity_anchor_cents=99_000,
        maximum_balance_anchor_cents=100_000,
        maximum_equity_anchor_cents=99_000,
        daily_floor_cents=90_000,
        maximum_floor_cents=80_000,
        decision_ns=150,
    )
    connection = _ScriptedOmsConnection(
        (
            "snapshot-cfd-1",
            True,
            1,
            140,
            160,
            "acct",
            100_000,
            99_000,
            139,
            3,
            3,
        )
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    oms._validate_cfd_admission_binding(connection.cursor(), binding)

    sql, parameters = connection.statements[0]
    assert "balance_cents" in sql and "equity_cents" in sql
    assert parameters == ("mt5_terminal", "acct")


def test_oms_rejects_stale_cfd_state_cursor() -> None:
    scope = BrokerScope("mt5_terminal", "acct")
    binding = CfdAdmissionBinding(
        policy_id="ftmo-test-v1",
        policy_identity_sha256="c" * 64,
        state_cursor=2,
        reconciliation_request_id="snapshot-cfd-1",
        snapshot_as_of_ns=140,
        account_balance_cents=100_000,
        account_equity_cents=99_000,
        account_observed_at_ns=139,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=100_000,
        daily_equity_anchor_cents=99_000,
        maximum_balance_anchor_cents=100_000,
        maximum_equity_anchor_cents=99_000,
        daily_floor_cents=90_000,
        maximum_floor_cents=80_000,
        decision_ns=150,
    )
    connection = _ScriptedOmsConnection(
        (
            "snapshot-cfd-1",
            True,
            1,
            140,
            160,
            "acct",
            100_000,
            99_000,
            139,
            3,
            3,
        )
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    with pytest.raises(OrderError, match="current clean reconciliation"):
        oms._validate_cfd_admission_binding(connection.cursor(), binding)

    assert "event_id_watermark" in connection.statements[0][0]


@pytest.mark.parametrize(
    ("request_id", "latest_row", "expected"),
    [
        ("snapshot-cfd-1", ("snapshot-cfd-1", True, 3, 3), 3),
        ("snapshot-old", ("snapshot-cfd-1", True, 3, 3), None),
        ("snapshot-cfd-1", ("snapshot-cfd-1", True, 3, 4), None),
        ("snapshot-cfd-1", ("snapshot-cfd-1", False, 3, 3), None),
    ],
)
def test_oms_returns_cursor_only_for_current_clean_reconciliation(
    request_id: str, latest_row: tuple[object, ...], expected: int | None
) -> None:
    scope = BrokerScope("mt5_terminal", "acct")
    connection = _ScriptedOmsConnection((1,), latest_row)
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    assert oms.latest_reconciliation_event_watermark(request_id) == expected
    assert connection.commits == 1
    assert "FOR UPDATE" in connection.statements[0][0]


def test_oms_persists_futures_admission_binding_with_the_intent_event() -> None:
    scope = BrokerScope("venue", "acct")
    intent = OrderIntent(
        "futures-order",
        "MES",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        150,
        scope=scope,
        strategy_id="registered-strategy",
    )
    binding = FuturesAdmissionBinding(
        policy_identity_sha256="a" * 64,
        instrument_mapping_sha256="b" * 64,
        risk_state_id="snapshot-1",
        risk_state_version=3,
        reconciliation_request_id="snapshot-1",
        snapshot_as_of_ns=140,
        account_observed_at_ns=139,
        account_equity_cents=100_000,
        decision_ns=150,
    )
    connection = _ScriptedOmsConnection(
        (1,),
        None,
        ("snapshot-1", True, 1, 140, 160, "acct", 100_000, 139, 3, 3),
        (0,),
        (21,),
        (asdict(intent), "intent", None, 0, 0, -1),
    )
    oms = DurableOMS(connection, scope, Lease(DurableOMS.lease_name(scope), "owner", 1))

    order = oms.record_intent(
        intent,
        "run-1",
        reserved_risk_cents=800,
        max_total_risk_cents=5_000,
        admission_binding=binding,
    )

    _, event_parameters = next(
        statement
        for statement in connection.statements
        if statement[0].startswith("INSERT INTO oms_order_events")
    )
    assert event_parameters is not None
    assert isinstance(event_parameters[5], str)
    event_payload = json.loads(event_parameters[5])
    _, intent_parameters = next(
        statement
        for statement in connection.statements
        if statement[0].startswith("INSERT INTO intents")
    )
    assert intent_parameters is not None
    assert order.intent == intent
    assert event_payload["admission_binding"] == asdict(binding)
    assert intent_parameters[-1] == payload_hash(
        {
            "intent": asdict(intent),
            "run_id": "run-1",
            "reserved_risk_cents": 800,
            "admission_binding": asdict(binding),
        }
    )
    assert connection.commits == 1
    assert connection.rollbacks == 0
