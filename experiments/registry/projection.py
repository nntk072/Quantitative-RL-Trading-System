"""Rebuildable DuckDB read model of the result registry, with one writer.

:func:`rebuild_registry` reads every canonical publication, reconciles duplicate
keys, checks arm and outcome consistency and blob integrity, and only then writes
a staging database and publishes it with one atomic rename. The writer holds the
same exclusive, non-blocking lock that :mod:`market_data.dataset_sql` uses for its
read model, so a second publisher is refused rather than interleaved.

The database is never the source of truth. A missing, stale or mismatched file is
replaced by a rebuild from the publications, and a fingerprint of the publication
digests decides whether a rebuild is needed.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactIntegrityError
from market_data.dataset_sql import writer_lock

from .catalog import METRIC_CATALOG
from .records import (
    Publication,
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    list_publication_files,
    parse_publication,
    row_key,
)
from .schema import (
    NOT_EVALUATED,
    REGISTRY_SCHEMA_VERSION,
    TABLE_BY_NAME,
    TABLES,
    ddl_statements,
    insert_statement,
)

RowMap = dict[tuple[Any, ...], dict[str, Any]]
Tables = dict[str, RowMap]


@dataclass(frozen=True, slots=True)
class RebuildReport:
    """What a rebuild read, reconciled, verified and published.

    Attributes:
        publications: Number of canonical publication files read.
        fingerprint: Fingerprint of the publication digests stored in the read model.
        row_counts: Rows stored per table after reconciliation.
        duplicate_rows: Identical rows stated by more than one publication, per table.
        blobs_verified: Blob references whose stored bytes were re-hashed.
    """

    publications: int
    fingerprint: str
    row_counts: Mapping[str, int]
    duplicate_rows: Mapping[str, int]
    blobs_verified: int


def fingerprint_of(digests: Sequence[str]) -> str:
    """Return the read model fingerprint for a set of publication digests.

    Args:
        digests: Publication digests in any order.

    Returns:
        SHA-256 over the schema version and the sorted digests.
    """
    payload = {"schema": REGISTRY_SCHEMA_VERSION, "publications": sorted(digests)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _reconcile(publications: Sequence[Publication]) -> tuple[Tables, dict[str, int]]:
    """Merge publications by primary key, deduplicating identical rows.

    Args:
        publications: Validated publications in digest order.

    Returns:
        Rows keyed by table and primary key, and the identical-duplicate count per table.

    Raises:
        RegistryConflictError: If two publications state different rows for one key.
    """
    tables: Tables = {}
    duplicates: dict[str, int] = defaultdict(int)
    for publication in publications:
        for name, rows in publication.tables.items():
            spec = TABLE_BY_NAME[name]
            bucket = tables.setdefault(name, {})
            for row in rows:
                key = row_key(spec, row)
                existing = bucket.get(key)
                if existing is None:
                    bucket[key] = row
                elif existing == row:
                    duplicates[name] += 1
                else:
                    raise RegistryConflictError(f"{name} {key} is stated differently twice")
    return tables, dict(duplicates)


def _check_arm_reconciliation(tables: Tables) -> None:
    """Check each study's arm-seed memberships against its declared expectations.

    Args:
        tables: Reconciled rows.

    Raises:
        RegistryIntegrityError: If a count differs or a membership disagrees with its run.
    """
    runs = tables.get("run_specs", {})
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tables.get("comparison_memberships", {}).values():
        by_study[row["study_id"]].append(row)
    for (study_id,), study in tables.get("study_specs", {}).items():
        members = by_study.get(study_id, [])
        if len(members) != study["expected_arm_seed_pairs"]:
            raise RegistryIntegrityError(
                f"study {study_id}: {len(members)} arm-seed memberships, "
                f"expected {study['expected_arm_seed_pairs']}"
            )
        distinct = {member["run_id"] for member in members}
        if len(distinct) != study["expected_unique_runs"]:
            raise RegistryIntegrityError(
                f"study {study_id}: {len(distinct)} unique runs, "
                f"expected {study['expected_unique_runs']}"
            )
        for member in members:
            run = runs.get((member["run_id"],))
            if run is None:
                raise RegistryIntegrityError(f"study {study_id} reports an unregistered run")
            if run["seed"] != member["seed"]:
                raise RegistryIntegrityError(f"study {study_id}: membership seed differs from run")


def _check_attempt_identity(tables: Tables) -> None:
    """Check that each attempt's resume identity belongs to the run it names.

    The row validator checks that an attempt id is ``<resume_id>/attempt-NNN``. This
    check, which needs two tables, checks that the attempt's ``run_id`` is a registered
    run and that the run's own ``resume_id`` is the one the attempt carries.

    Args:
        tables: Reconciled rows.

    Raises:
        RegistryIntegrityError: If an attempt names an unregistered run, or its resume
            identity belongs to a different run.
    """
    runs = tables.get("run_specs", {})
    for (attempt_id,), attempt in tables.get("run_attempts", {}).items():
        run = runs.get((attempt["run_id"],))
        if run is None:
            raise RegistryIntegrityError(f"attempt {attempt_id} names an unregistered run")
        if run["resume_id"] != attempt["resume_id"]:
            raise RegistryIntegrityError(
                f"attempt {attempt_id} carries a resume identity that is not its run's"
            )


def _check_outcomes(tables: Tables) -> None:
    """Check that each attempt's outcome agrees with every evaluation it has.

    Args:
        tables: Reconciled rows.

    Raises:
        RegistryIntegrityError: If an attempt disagrees with its evaluations or metric
            rows are missing for an evaluation.
    """
    statuses: dict[str, set[str]] = defaultdict(set)
    for row in tables.get("evaluations", {}).values():
        statuses[row["attempt_id"]].add(row["status"])
    for (attempt_id,), attempt in tables.get("run_attempts", {}).items():
        seen = statuses.get(attempt_id, set())
        if seen and seen != {attempt["scientific_outcome"]}:
            raise RegistryIntegrityError(
                f"attempt {attempt_id} reports {attempt['scientific_outcome']} "
                f"but its evaluations state {sorted(seen)}"
            )
        if not seen and attempt["scientific_outcome"] != NOT_EVALUATED:
            raise RegistryIntegrityError(f"attempt {attempt_id} has an outcome but no evaluation")
    counts: dict[str, int] = defaultdict(int)
    for row in tables.get("metrics", {}).values():
        counts[row["evaluation_id"]] += 1
    for (evaluation_id,) in tables.get("evaluations", {}):
        if counts.get(evaluation_id, 0) != len(METRIC_CATALOG):
            raise RegistryIntegrityError(
                f"evaluation {evaluation_id} has {counts.get(evaluation_id, 0)} metric rows, "
                f"expected {len(METRIC_CATALOG)}"
            )


def _check_blobs(blobs: BlobStore, tables: Tables) -> int:
    """Re-hash every referenced blob and check its size.

    Args:
        blobs: Blob store that must hold every referenced object.
        tables: Reconciled rows.

    Returns:
        Number of blobs verified.

    Raises:
        RegistryIntegrityError: If a blob is missing, corrupt or of another size.
    """
    verified = 0
    for (digest,), row in tables.get("artifact_refs", {}).items():
        try:
            path = blobs.verified_path(digest)
        except ArtifactIntegrityError as exc:
            raise RegistryIntegrityError(f"artifact sha256:{digest} fails verification") from exc
        if path.stat().st_size != row["size_bytes"]:
            raise RegistryIntegrityError(f"artifact sha256:{digest} has another size")
        verified += 1
    return verified


def _check_foreign_keys(con: duckdb.DuckDBPyConnection) -> None:
    """Refuse a staged database in which any declared reference dangles.

    Args:
        con: Connection to the staging database.

    Raises:
        RegistryIntegrityError: If a referencing row has no referenced row.
    """
    for table in TABLES:
        for fk in table.foreign_keys:
            dangling = con.execute(
                f"SELECT count(*) FROM {table.name} AS c "
                f"LEFT JOIN {fk.table} AS p ON c.{fk.column} = p.{fk.ref_column} "
                f"WHERE c.{fk.column} IS NOT NULL AND p.{fk.ref_column} IS NULL"
            ).fetchone()
            if dangling is not None and dangling[0]:
                raise RegistryIntegrityError(
                    f"{table.name}.{fk.column} has {dangling[0]} dangling references"
                )


def _build_database(
    path: Path, tables: Tables, fingerprint: str, publications: int
) -> dict[str, int]:
    """Create a complete staging database from reconciled rows.

    Args:
        path: Staging database path; it must not exist.
        tables: Reconciled rows.
        fingerprint: Fingerprint to store in the metadata table.
        publications: Publication count to store in the metadata table.

    Returns:
        Stored row count per table.
    """
    con = duckdb.connect(str(path))
    try:
        for statement in ddl_statements():
            con.execute(statement)
        meta = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "publications": str(publications),
        }
        for key, value in sorted(meta.items()):
            con.execute("INSERT INTO registry_meta VALUES (?, ?)", [key, value])
        counts: dict[str, int] = {}
        for table in TABLES:
            rows = tables.get(table.name, {})
            ordered = [rows[key] for key in sorted(rows, key=repr)]
            if ordered:
                con.executemany(
                    insert_statement(table),
                    [tuple(row[column] for column in table.column_names) for row in ordered],
                )
            counts[table.name] = len(ordered)
        _check_foreign_keys(con)
    finally:
        con.close()
    return counts


def _remove_database_files(path: Path) -> None:
    """Delete a database file and its write-ahead log, if present.

    Args:
        path: Database file path.
    """
    path.unlink(missing_ok=True)
    path.with_name(path.name + ".wal").unlink(missing_ok=True)


def rebuild_registry(layout: RegistryLayout, blobs: BlobStore) -> RebuildReport:
    """Rebuild the read model from every canonical publication and publish it atomically.

    Args:
        layout: Registry layout.
        blobs: Blob store holding every object the publications reference.

    Returns:
        What was read, reconciled and verified.

    Raises:
        ReadModelBusyError: If another writer holds the lock.
        RegistryIntegrityError: If a publication, reconciliation, arm, outcome, blob or
            reference check fails. The previous read model stays in place.
    """
    layout.root.mkdir(parents=True, exist_ok=True)
    with writer_lock(layout.database):
        files = list_publication_files(layout)
        publications = [
            parse_publication(path.read_bytes(), digest=digest) for digest, path in files
        ]
        tables, duplicates = _reconcile(publications)
        _check_arm_reconciliation(tables)
        _check_attempt_identity(tables)
        _check_outcomes(tables)
        verified = _check_blobs(blobs, tables)
        fingerprint = fingerprint_of([digest for digest, _ in files])
        staging = layout.database.with_name(f".{layout.database.name}.{os.getpid()}.staging")
        _remove_database_files(staging)
        published = False
        counts: dict[str, int] = {}
        try:
            counts = _build_database(staging, tables, fingerprint, len(files))
            layout.database.with_name(layout.database.name + ".wal").unlink(missing_ok=True)
            os.replace(staging, layout.database)
            published = True
        finally:
            if not published:
                _remove_database_files(staging)
    return RebuildReport(
        publications=len(files),
        fingerprint=fingerprint,
        row_counts=counts,
        duplicate_rows=duplicates,
        blobs_verified=verified,
    )


def _verified_digests(layout: RegistryLayout) -> list[str]:
    """Return the publication digests after re-hashing every publication file.

    Args:
        layout: Registry layout.

    Returns:
        Digests of the publications, in digest order.

    Raises:
        RegistryIntegrityError: If a publication file no longer hashes to its name.
    """
    digests: list[str] = []
    for digest, path in list_publication_files(layout):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RegistryIntegrityError(f"publication {digest} was modified after it was written")
        digests.append(digest)
    return digests


def registry_is_current(layout: RegistryLayout) -> bool:
    """Return True when the read model was built from exactly the present publications.

    Every publication is re-hashed, so a modified file makes the model stale and is
    reported rather than served. A missing, unreadable or differently versioned model
    is not current.

    Args:
        layout: Registry layout.

    Returns:
        Whether the stored fingerprint and schema version match the publication store.

    Raises:
        RegistryIntegrityError: If a publication file no longer matches its name.
    """
    if not layout.database.is_file():
        return False
    expected = fingerprint_of(_verified_digests(layout))
    try:
        con = duckdb.connect(str(layout.database), read_only=True)
    except duckdb.Error:
        return False
    try:
        stored = dict(con.execute("SELECT key, value FROM registry_meta").fetchall())
    except duckdb.Error:
        return False
    finally:
        con.close()
    return (
        stored.get("schema_version") == REGISTRY_SCHEMA_VERSION
        and stored.get("fingerprint") == expected
    )


def ensure_registry(layout: RegistryLayout, blobs: BlobStore) -> bool:
    """Rebuild the read model only when it is not current.

    Args:
        layout: Registry layout.
        blobs: Blob store for verification during a rebuild.

    Returns:
        True when a rebuild ran.
    """
    if registry_is_current(layout):
        return False
    rebuild_registry(layout, blobs)
    return True


def open_registry(layout: RegistryLayout, blobs: BlobStore) -> duckdb.DuckDBPyConnection:
    """Bring the read model up to date, then open it read-only.

    Readers never write. If the model is stale and another writer holds the lock,
    the call fails rather than returning stale rows.

    Args:
        layout: Registry layout.
        blobs: Blob store for verification during a rebuild.

    Returns:
        A read-only connection to the current read model.
    """
    ensure_registry(layout, blobs)
    return duckdb.connect(str(layout.database), read_only=True)


__all__ = [
    "RebuildReport",
    "Publication",
    "ensure_registry",
    "fingerprint_of",
    "open_registry",
    "rebuild_registry",
    "registry_is_current",
]
