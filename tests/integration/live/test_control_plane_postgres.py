"""Control plane against a real PostgreSQL server (B8). Skipped unless ``PGDSN`` is set.

Runs the migration, then exercises the repository classes: a second lease owner is refused, a repeated intent,
fill and outbox key are each stored once. Uses a dedicated schema-less test run: it truncates the control-plane
tables first, so point ``PGDSN`` only at a disposable database.
"""

from __future__ import annotations

import datetime as dt
import os

import pytest

psycopg = pytest.importorskip("psycopg")

DSN = os.environ.get("PGDSN")
if not DSN:
    pytest.skip(
        "PGDSN not set: control-plane PostgreSQL test needs a disposable database",
        allow_module_level=True,
    )

from live.control_plane.migration_runner import migrate  # noqa: E402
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
