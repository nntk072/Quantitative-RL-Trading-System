"""Unit tests for the control plane: migration runner and repositories over a fake DB-API connection.

No PostgreSQL server is used. The fake connection records every statement and parameter tuple and
returns scripted row counts and fetch results, so each repository branch is exercised without a
database. The SQL text itself is checked only for the key clauses the idempotency rules depend on.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from live.control_plane import migration_runner
from live.control_plane.migration_runner import MigrationError, discover, migrate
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

    def cursor(self) -> _FakeCursor:
        """Return a cursor bound to this connection."""
        return _FakeCursor(self)

    def commit(self) -> None:
        """Count one commit."""
        self.commits += 1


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
    names = [name for name, _digest, _sql in discover()]
    assert names[0] == "0001_init.sql"
    assert migration_runner.MIGRATIONS_DIR.name == "migrations"


def test_migrate_applies_pending_migrations_in_order_and_records_each(tmp_path: Path) -> None:
    """On an empty ledger every migration runs and is recorded, in one committed transaction."""
    first, second = "CREATE TABLE a (x INTEGER);", "CREATE TABLE b (y INTEGER);"
    _write_migrations(tmp_path, {"0001_create_a.sql": first, "0002_add_b.sql": second})
    connection = _FakeConnection(fetch_all=[])
    applied = migrate(connection, tmp_path)
    assert applied == ["0001_create_a.sql", "0002_add_b.sql"]
    assert connection.commits == 1
    sql_seen = [sql for sql, _params in connection.statements]
    assert sql_seen[0].startswith("CREATE TABLE IF NOT EXISTS schema_migrations")
    assert sql_seen[1] == "SELECT name, sha256 FROM schema_migrations"
    assert connection.statements[2] == (first, None)
    assert connection.statements[3] == (
        "INSERT INTO schema_migrations (name, sha256) VALUES (%s, %s)",
        ("0001_create_a.sql", _sha(first)),
    )
    assert connection.statements[4] == (second, None)
    assert connection.statements[5][1] == ("0002_add_b.sql", _sha(second))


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
    assert "ON CONFLICT (client_order_id) DO NOTHING" in sql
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
    assert "ON CONFLICT (execution_id) DO NOTHING" in new.statements[0][0]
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
