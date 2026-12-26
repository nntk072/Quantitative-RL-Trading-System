"""Numbered SQL migrations with checksums. Applied in order; a changed applied file refuses.

The runner keeps a ``schema_migrations`` table with each file's SHA-256. Applying a migration runs
its SQL and records it in one transaction, so a failed migration leaves no record behind. A file
whose checksum differs from the recorded one stops the run: an applied migration is never edited.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class MigrationError(RuntimeError):
    """A migration cannot be applied: a checksum changed or the files are not in sequence."""


def discover(directory: Path = MIGRATIONS_DIR) -> list[tuple[str, str, str]]:
    """Return ``(name, sha256, sql)`` for every migration in order.

    Args:
        directory: Directory of ``NNNN_name.sql`` files.

    Returns:
        The migrations sorted by name.

    Raises:
        MigrationError: If the numbers are not consecutive from 0001.
    """
    files = sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    found: list[tuple[str, str, str]] = []
    for expected, path in enumerate(files, start=1):
        if int(path.name[:4]) != expected:
            raise MigrationError(f"migration {path.name} is out of sequence")
        sql = path.read_text(encoding="utf-8")
        found.append((path.name, hashlib.sha256(sql.encode("utf-8")).hexdigest(), sql))
    return found


def migrate(connection: Any, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every pending migration on a DB-API connection (psycopg style, ``%s`` placeholders).

    Args:
        connection: An open DB-API connection with autocommit disabled.
        directory: Directory of migrations.

    Returns:
        Names of the migrations applied in this call.

    Raises:
        MigrationError: If an applied migration's checksum no longer matches its file.
    """
    migrations = discover(directory)
    applied: list[str] = []
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(hashtext('qrl_control_plane_migrations'))")
            cursor.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " name TEXT PRIMARY KEY, sha256 TEXT NOT NULL,"
                " applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
            )
            cursor.execute("SELECT name, sha256 FROM schema_migrations")
            recorded = {name: digest for name, digest in cursor.fetchall()}
            for name, digest, sql in migrations:
                if name in recorded:
                    if recorded[name] != digest:
                        raise MigrationError(f"{name} changed after it was applied")
                    continue
                cursor.execute(sql)
                cursor.execute(
                    "INSERT INTO schema_migrations (name, sha256) VALUES (%s, %s)", (name, digest)
                )
                applied.append(name)
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    return applied
