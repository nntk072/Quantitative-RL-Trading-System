"""Project a verified registry publication through an optional MLflow client seam."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from .errors import TrackingError

if TYPE_CHECKING:
    from experiments.registry.records import Publication, RegistryLayout


@dataclass(frozen=True, slots=True)
class MetricProjection:
    """One registry metric identified by evaluation, window, name, and aggregation."""

    evaluation_id: str
    name: str
    window: str
    aggregation: str
    value: float | None
    unit: str
    validity: str


@dataclass(frozen=True, slots=True)
class RunProjection:
    """Descriptive metadata keyed by the immutable publication digest and attempt ID."""

    publication_sha256: str
    run_id: str
    attempt_id: str
    engineering_status: str
    scientific_outcome: str
    artifact_sha256: tuple[str, ...]
    metrics: tuple[MetricProjection, ...]


class MlflowProjectionClient(Protocol):
    """Binding for a pinned backend that can atomically reconcile a projection key."""

    def project_once(self, projection: RunProjection) -> RunProjection:
        """Create the projection if absent, or read the existing immutable record.

        Args:
            projection: Registry metadata keyed by ``(publication_sha256, attempt_id)``.

        Returns:
            The stored metadata. The key must survive retries after an ambiguous reply.
        """
        ...


def _snapshot(
    publication: Publication,
    layout: RegistryLayout,
    publication_sha256: str,
    attempt_id: str,
) -> RunProjection:
    """Select attempt metadata and verify all referenced blobs before export.

    Args:
        publication: Immutable registry publication to project.
        layout: Resolved registry and blob-store locations.
        publication_sha256: Content hash identifying the publication.
        attempt_id: Registered run-attempt identifier to export.

    Returns:
        A projection containing verified artifact hashes and evaluation metrics.

    Raises:
        TrackingError: If the attempt is missing or ambiguous.
        FileNotFoundError: If a referenced artifact blob is unavailable.
        ValueError: If a referenced blob fails hash verification.
    """
    from artifacts.blobs import BlobStore

    tables = publication.tables
    attempts = [row for row in tables.get("run_attempts", ()) if row["attempt_id"] == attempt_id]
    if len(attempts) != 1:
        raise TrackingError("MLflow projection requires exactly one matching attempt")
    attempt = attempts[0]
    evaluations = {
        row["evaluation_id"]: row["ledger_identity"]
        for row in tables.get("evaluations", ())
        if row["attempt_id"] == attempt_id
    }
    hashes = {attempt["config_sha256"], *evaluations.values()}
    hashes.update(
        row["artifact_sha256"]
        for row in tables.get("checkpoints", ())
        if row["attempt_id"] == attempt_id
    )
    hashes.update(
        row["artifact_sha256"]
        for row in tables.get("ledger_artifacts", ())
        if row["evaluation_id"] in evaluations
    )
    blobs = BlobStore(layout.blobs)
    for digest in hashes:
        blobs.verified_path(digest)
    metrics = tuple(
        MetricProjection(
            row["evaluation_id"],
            row["metric_name"],
            row["metric_window"],
            row["aggregation"],
            row["value"],
            row["unit"],
            row["validity"],
        )
        for row in tables.get("metrics", ())
        if row["evaluation_id"] in evaluations
    )
    return RunProjection(
        publication_sha256,
        attempt["run_id"],
        attempt_id,
        attempt["engineering_status"],
        attempt["scientific_outcome"],
        tuple(sorted(hashes)),
        metrics,
    )


def project_run(
    client: MlflowProjectionClient, layout: RegistryLayout, publication_sha256: str, attempt_id: str
) -> RunProjection:
    """Send one digest-verified registry snapshot and compare the stored metadata.

    Args:
        client: Optional binding with conditional, immutable writes.
        layout: Authoritative local registry and blob-store layout.
        publication_sha256: Digest naming the canonical publication file.
        attempt_id: Attempt recorded in that publication.

    Returns:
        Matching stored metadata for the attempt snapshot.

    Raises:
        TrackingError: If the identity is invalid, missing, ambiguous or disagrees with the client.
        RegistryIntegrityError: If the local publication fails registry validation.
        ArtifactIntegrityError: If a referenced blob fails local integrity checks.
        OSError: If a local file cannot be read.
    """
    from experiments.registry.records import parse_publication

    if not re.fullmatch(r"[0-9a-f]{64}", publication_sha256):
        raise TrackingError("MLflow requires a registry publication SHA-256")
    path = layout.publications / f"{publication_sha256}.json"
    publication = parse_publication(path.read_bytes(), digest=publication_sha256)
    projection = _snapshot(publication, layout, publication_sha256, attempt_id)
    try:
        stored = client.project_once(projection)
    except Exception:
        raise TrackingError("MLflow projection failed") from None
    if stored != projection:
        raise TrackingError("MLflow projection identity mismatch")
    return stored
