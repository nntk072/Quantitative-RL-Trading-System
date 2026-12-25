"""Canonical publications: the immutable offline truth the registry projects.

A publication is one JSON document holding typed rows for any subset of the
registry tables. Its file name is the SHA-256 of its canonical bytes, so a
publication cannot change after it is written and an identical re-publication is
a no-op. Workers only ever create new publication files, which makes concurrent
publication safe without any shared database writer.

Schema version 9 is the current form. Versions 0-9 remain readable. Version 0
metric rows are backfilled with ``validity`` and ``validity_reason``; evaluation
rows in versions 0-6 default the optional model artifact identity to ``None``.
Version 8 admits ``mixed`` as the attempt-level summary when one attempt owns
evaluations with distinct exact statuses; each evaluation status remains unchanged.
Version 9 adds immutable attempt start and terminal events; older attempt rows
remain valid without lifecycle events.
Unknown versions are refused, and older run-attempt shapes without a resume
identity remain invalid.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artifacts.atomic import write_bytes_atomic
from artifacts.blobs import BlobStore

from .schema import (
    PUBLICATION_SCHEMA,
    PUBLICATION_SCHEMA_VERSION,
    SUPPORTED_PUBLICATION_VERSIONS,
    TABLE_BY_NAME,
    TERMINAL_ENGINEERING_STATUSES,
    TableSpec,
)


class RegistryIntegrityError(ValueError):
    """A publication, row, reference or reconciliation check failed; the projection is refused."""


class RegistryConflictError(RegistryIntegrityError):
    """Two publications state different rows for the same key."""


@dataclass(frozen=True, slots=True)
class RegistryLayout:
    """Locations of the canonical publications, blob store and disposable read model.

    Attributes:
        root: Registry root directory.
    """

    root: Path

    @property
    def publications(self) -> Path:
        """Return the directory of canonical publication files.

        Returns:
            Publication directory.
        """
        return self.root / "publications"

    @property
    def blobs(self) -> Path:
        """Return the blob store root used for content-addressed objects.

        Returns:
            Blob store directory.
        """
        return self.root / "blobs"

    @property
    def database(self) -> Path:
        """Return the disposable DuckDB read model path.

        Returns:
            Read model file.
        """
        return self.root / "registry.duckdb"


def _artifact_row(blobs: BlobStore, sha256: str, media_type: str) -> dict[str, Any]:
    """Return the ``artifact_refs`` row for a verified stored blob.

    Args:
        blobs: Blob store holding the object.
        sha256: Digest of the object.
        media_type: Media type recorded with the reference.

    Returns:
        One ``artifact_refs`` row.
    """
    return {
        "sha256": sha256,
        "media_type": media_type,
        "size_bytes": blobs.verified_path(sha256).stat().st_size,
    }


@dataclass(frozen=True, slots=True)
class Publication:
    """Validated typed rows of one producer's publication, in canonical version 1 form.

    Attributes:
        producer: Label of the producing process or stage; recorded, not trusted.
        tables: Validated rows keyed by table name, sorted by primary key.
    """

    producer: str
    tables: Mapping[str, tuple[dict[str, Any], ...]]

    def to_bytes(self) -> bytes:
        """Return the canonical JSON bytes that the file name digests.

        Returns:
            Canonical UTF-8 JSON.
        """
        body = {
            "schema": PUBLICATION_SCHEMA,
            "schema_version": PUBLICATION_SCHEMA_VERSION,
            "producer": self.producer,
            "tables": {name: list(self.tables[name]) for name in sorted(self.tables)},
        }
        return _canonical_json(body)

    def digest(self) -> str:
        """Return the SHA-256 of the canonical bytes.

        Returns:
            Lowercase hexadecimal digest.
        """
        return hashlib.sha256(self.to_bytes()).hexdigest()


def _canonical_json(value: Any) -> bytes:
    """Serialize a value with sorted keys, no NaN and no whitespace.

    Args:
        value: JSON-compatible value.

    Returns:
        Canonical UTF-8 bytes.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def row_key(table: TableSpec, row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the primary-key values of a row.

    Args:
        table: Table the row belongs to.
        row: Normalized row.

    Returns:
        Tuple of key values in primary-key order.
    """
    return tuple(row[column] for column in table.primary_key)


def _is_int(value: Any) -> bool:
    """Return True for integers, excluding booleans.

    Args:
        value: Candidate value.

    Returns:
        Whether the value is an integer and not a bool.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _coerce_value(table: TableSpec, name: str, column_kind: str, value: Any) -> Any:
    """Check one non-null value against its declared domain and return it normalized.

    Args:
        table: Table the value belongs to, for messages.
        name: Column name, for messages.
        column_kind: Declared kind of the column.
        value: Candidate value.

    Returns:
        The value, with reals as floats.

    Raises:
        RegistryIntegrityError: If the value is outside its declared domain.
    """
    where = f"{table.name}.{name}"
    if column_kind == "text":
        if not isinstance(value, str) or not value:
            raise RegistryIntegrityError(f"{where} must be a non-empty string")
        return value
    if column_kind == "int":
        if not _is_int(value) or value < 0:
            raise RegistryIntegrityError(f"{where} must be a non-negative integer")
        return value
    if column_kind == "real":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RegistryIntegrityError(f"{where} must be a number or null")
        if not math.isfinite(float(value)):
            raise RegistryIntegrityError(
                f"{where} is not finite; store the value as null with an explicit validity"
            )
        return float(value)
    if not isinstance(value, bool):
        raise RegistryIntegrityError(f"{where} must be a boolean")
    return value


def _check_cross_column(table: TableSpec, row: Mapping[str, Any]) -> None:
    """Check the invariants that relate several columns of one row.

    Args:
        table: Table the row belongs to.
        row: Normalized row.

    Raises:
        RegistryIntegrityError: If the row violates a cross-column invariant.
    """
    name = table.name
    if name == "metrics":
        if (row["validity"] == "valid") != (row["value"] is not None):
            raise RegistryIntegrityError(
                "metrics: a value is present exactly when validity is 'valid' "
                f"({row['metric_name']} is {row['validity']})"
            )
        if row["validity"] == "unavailable" and row["validity_reason"] is None:
            raise RegistryIntegrityError(
                f"metrics: unavailable {row['metric_name']} needs a reason"
            )
    elif name == "run_attempts":
        if row["attempt_id"] != f"{row['resume_id']}/attempt-{row['attempt_number']:03d}":
            raise RegistryIntegrityError("run_attempts: attempt_id must name resume_id and number")
        if row["attempt_number"] < 1:
            raise RegistryIntegrityError("run_attempts: attempt numbers start at 1")
        if row["engineering_status"] in ("failed", "interrupted", "blocked") and (
            row["failure_reason"] is None
        ):
            raise RegistryIntegrityError("run_attempts: failed attempts need a failure reason")
    elif name == "run_attempt_events":
        expected_id = f"{row['resume_id']}/attempt-{row['attempt_number']:03d}"
        if row["attempt_id"] != expected_id or row["attempt_number"] < 1:
            raise RegistryIntegrityError(
                "run_attempt_events: attempt id must name its resume identity and number"
            )
        if row["phase"] == "start":
            if (
                row["engineering_status"] != "running"
                or row["failure_reason"] is not None
                or row["attempt_config_sha256"] is not None
            ):
                raise RegistryIntegrityError(
                    "run_attempt_events: start events must be running and cannot have a reason "
                    "or resolved config"
                )
        elif row["engineering_status"] not in TERMINAL_ENGINEERING_STATUSES:
            raise RegistryIntegrityError(
                "run_attempt_events: terminal events need a terminal engineering status"
            )
        elif row["engineering_status"] == "succeeded" and row["failure_reason"] is not None:
            raise RegistryIntegrityError(
                "run_attempt_events: successful terminal events cannot have a failure reason"
            )
        elif row["engineering_status"] != "succeeded" and row["failure_reason"] is None:
            raise RegistryIntegrityError(
                "run_attempt_events: failed terminal events need a failure reason"
            )
    elif name == "evaluations":
        if (row["status"] == "invalid") != row["is_invalid"]:
            raise RegistryIntegrityError("evaluations: status 'invalid' and is_invalid disagree")
        if row["status"] == "complete" and any(
            row[flag] for flag in ("is_invalid", "is_breached", "is_incomplete", "is_no_trade")
        ):
            raise RegistryIntegrityError("evaluations: a complete episode has no outcome flags")
        for column, kind in (("reasons", list), ("ledger_rows", dict)):
            try:
                parsed = json.loads(row[column])
            except json.JSONDecodeError as exc:
                raise RegistryIntegrityError(f"evaluations.{column} is not JSON") from exc
            if not isinstance(parsed, kind):
                raise RegistryIntegrityError(f"evaluations.{column} has the wrong JSON type")
    elif name == "optuna_trials":
        if row["trial_id"] != f"{row['study_id']}/trial-{row['trial_number']:06d}":
            raise RegistryIntegrityError(
                "optuna_trials: trial_id must derive from study and number"
            )
        for column in ("study_design_sha256", "objective_sha256"):
            digest = row[column]
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise RegistryIntegrityError(f"optuna_trials: {column} must be a SHA-256 digest")
        complete = row["state"] == "complete"
        if complete != (row["value"] is not None):
            raise RegistryIntegrityError(
                "optuna_trials: only complete trials have an objective value"
            )
        if complete == (row["failure_reason"] is not None):
            raise RegistryIntegrityError("optuna_trials: non-complete trials need a failure reason")


def normalize_row(table: TableSpec, row: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one row against its table declaration and return the normalized copy.

    Args:
        table: Declared table.
        row: Candidate row, keyed by column name.

    Returns:
        Normalized row with exactly the table's columns.

    Raises:
        RegistryIntegrityError: If columns differ, a value is outside its domain, or a
            cross-column invariant fails.
    """
    expected = set(table.column_names)
    if set(row) != expected:
        mismatch = sorted(set(row) ^ expected)
        raise RegistryIntegrityError(
            f"{table.name}: columns differ from the declaration: {mismatch}"
        )
    out: dict[str, Any] = {}
    for column in table.columns:
        value = row[column.name]
        if value is None:
            if not column.nullable:
                raise RegistryIntegrityError(f"{table.name}.{column.name} may not be null")
            out[column.name] = None
            continue
        normalized = _coerce_value(table, column.name, column.kind, value)
        if column.choices is not None and normalized not in column.choices:
            raise RegistryIntegrityError(
                f"{table.name}.{column.name} must be one of {list(column.choices)}"
            )
        out[column.name] = normalized
    _check_cross_column(table, out)
    return out


def _migrate_metric_row_v0(row: Mapping[str, Any]) -> dict[str, Any]:
    """Backfill validity on a version 0 metric row from its value.

    Version 0 could not name an unavailability reason, so the backfill never
    produces ``unavailable``; those rows keep ``missing`` and no reason. A
    non-finite value becomes ``non_finite`` with the value stored as null.

    Args:
        row: Version 0 metric row.

    Returns:
        The row with ``validity`` and ``validity_reason`` filled in.
    """
    migrated = dict(row)
    value = migrated.get("value")
    migrated.setdefault("validity_reason", None)
    if "validity" in migrated:
        return migrated
    if value is None:
        migrated["validity"] = "missing"
    elif isinstance(value, float) and not math.isfinite(value):
        migrated["validity"] = "non_finite"
        migrated["value"] = None
    else:
        migrated["validity"] = "valid"
    return migrated


def _tables_from_document(
    document: Mapping[str, Any], version: int
) -> dict[str, list[dict[str, Any]]]:
    """Return raw rows from a decoded publication, migrated to the version 1 shape.

    Args:
        document: Decoded publication object.
        version: Schema version of the document.

    Returns:
        Raw rows keyed by table name.

    Raises:
        RegistryIntegrityError: If the table section has an unexpected shape.
    """
    tables = document.get("tables")
    if not isinstance(tables, Mapping):
        raise RegistryIntegrityError("publication tables must be a mapping")
    raw: dict[str, list[dict[str, Any]]] = {}
    for name, rows in tables.items():
        if name not in TABLE_BY_NAME:
            raise RegistryIntegrityError(f"publication names an unknown table: {name}")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise RegistryIntegrityError(f"publication table {name} must be a list of objects")
        if version == 0 and name == "metrics":
            raw[name] = [_migrate_metric_row_v0(row) for row in rows]
        elif version < 7 and name == "evaluations":
            raw[name] = [
                (
                    {**row, "model_artifact_sha256": None}
                    if "model_artifact_sha256" not in row
                    else row
                )
                for row in rows
            ]
        else:
            raw[name] = list(rows)
    return raw


def publication_from_rows(
    producer: str, rows: Mapping[str, Iterable[Mapping[str, Any]]]
) -> Publication:
    """Validate typed rows and build a publication.

    Args:
        producer: Non-empty label of the producing stage.
        rows: Rows keyed by table name.

    Returns:
        A validated publication with rows sorted by primary key.

    Raises:
        RegistryIntegrityError: If the producer is empty or a row is invalid.
    """
    if not producer:
        raise RegistryIntegrityError("publication producer must be non-empty")
    tables: dict[str, tuple[dict[str, Any], ...]] = {}
    for name, table_rows in rows.items():
        table = TABLE_BY_NAME.get(name)
        if table is None:
            raise RegistryIntegrityError(f"unknown registry table: {name}")
        normalized = [normalize_row(table, row) for row in table_rows]
        if name == "optuna_trials":
            check_optuna_trial_identity(normalized)
        normalized.sort(key=lambda item: _canonical_json([item[c] for c in table.primary_key]))
        tables[name] = tuple(normalized)
    return Publication(producer=producer, tables=tables)


def check_optuna_trial_identity(rows: Iterable[Mapping[str, Any]]) -> None:
    """Require every trial in a study to share its frozen design identity.

    Args:
        rows: Trial rows from one publication or a reconciled registry.

    Raises:
        RegistryIntegrityError: If rows for one study disagree on the design,
            objective, dataset, or sampler seed.
    """
    identities: dict[str, tuple[str, str, str, int]] = {}
    for row in rows:
        study_id = str(row["study_id"])
        identity = (
            str(row["study_design_sha256"]),
            str(row["objective_sha256"]),
            str(row["dataset_id"]),
            int(row["sampler_seed"]),
        )
        previous = identities.setdefault(study_id, identity)
        if previous != identity:
            raise RegistryIntegrityError(
                f"optuna_trials for study {study_id} mix frozen study identities"
            )


def parse_publication(data: bytes, *, digest: str) -> Publication:
    """Decode, verify and validate one publication file.

    Args:
        data: Exact file bytes.
        digest: Digest the file name claims; must equal the SHA-256 of ``data``.

    Returns:
        The validated publication in version 1 form.

    Raises:
        RegistryIntegrityError: If the digest, schema, version or any row is invalid.
    """
    if hashlib.sha256(data).hexdigest() != digest:
        raise RegistryIntegrityError(f"publication bytes do not match their name {digest}")
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RegistryIntegrityError(f"publication {digest} is not valid JSON") from exc
    if not isinstance(document, dict) or document.get("schema") != PUBLICATION_SCHEMA:
        raise RegistryIntegrityError(f"publication {digest} has the wrong schema")
    version = document.get("schema_version", 0)
    if version not in SUPPORTED_PUBLICATION_VERSIONS:
        raise RegistryIntegrityError(f"publication {digest} has unsupported version {version!r}")
    producer = document.get("producer")
    if not isinstance(producer, str):
        raise RegistryIntegrityError(f"publication {digest} has no producer")
    return publication_from_rows(producer, _tables_from_document(document, int(version)))


def store_publication(layout: RegistryLayout, publication: Publication) -> Path:
    """Write a publication file once, atomically, under its digest.

    An existing file with the same name must hold identical bytes; otherwise the
    store is corrupt and nothing is written.

    Args:
        layout: Registry layout.
        publication: Validated publication.

    Returns:
        Path of the publication file.

    Raises:
        RegistryIntegrityError: If a file with this name holds different bytes.
    """
    payload = publication.to_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    path = layout.publications / f"{digest}.json"
    if path.exists():
        if path.read_bytes() != payload:
            raise RegistryIntegrityError(f"publication {digest} exists with different bytes")
        return path
    layout.publications.mkdir(parents=True, exist_ok=True)
    return write_bytes_atomic(path, payload)


def list_publication_files(layout: RegistryLayout) -> list[tuple[str, Path]]:
    """Return publication digests and paths in digest order.

    Args:
        layout: Registry layout.

    Returns:
        Pairs of digest and path, sorted by digest. Temporary files are ignored.

    Raises:
        RegistryIntegrityError: If a non-temporary file name is not a digest.
    """
    if not layout.publications.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for path in layout.publications.iterdir():
        if path.name.startswith("."):
            continue
        if path.suffix != ".json" or len(path.stem) != 64:
            raise RegistryIntegrityError(f"unexpected file in publication store: {path.name}")
        found.append((path.stem, path))
    return sorted(found)
