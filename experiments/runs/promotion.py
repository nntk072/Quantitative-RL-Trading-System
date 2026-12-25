"""Registered experiment-run entry point for baseline artifact promotion."""

from __future__ import annotations

from pathlib import Path

from artifacts.blobs import BlobStore
from artifacts.identity import file_sha256
from artifacts.manifest import ArtifactManifest
from artifacts.promotion import Validator
from experiments.registry.projection import open_registry
from experiments.registry.publish import promote_and_publish_baseline
from experiments.registry.records import (
    Publication,
    RegistryIntegrityError,
    RegistryLayout,
)


def promote_registered_run(
    registry_root: str | Path,
    *,
    promotion_id: str,
    source_run_id: str,
    source: str | Path,
    destination: str | Path,
    manifest: ArtifactManifest,
    validate: Validator,
    decided_at: str,
) -> Publication:
    """Promote an artifact only when its source is a registered successful run.

    Registration and completion are read from immutable publications. The
    source bytes must match a checkpoint bound to a successful attempt of this
    run. The registry publisher remains responsible for gate evidence, artifact
    identity, and idempotent decision publication.

    Args:
        registry_root: Root containing the canonical registry publications.
        promotion_id: Stable identity for this promotion decision.
        source_run_id: Registered run that produced the source checkpoint.
        source: Candidate checkpoint file to promote.
        destination: Baseline artifact destination.
        manifest: Expected manifest for the promoted artifact.
        validate: Artifact and statistical gate validator.
        decided_at: Timestamp for the promotion decision.

    Returns:
        The stored or newly published baseline promotion decision.

    Raises:
        RegistryIntegrityError: If the run, successful checkpoint binding, or
            source file is missing or inconsistent.
    """
    layout = RegistryLayout(Path(registry_root))
    source_path = Path(source)
    if not source_path.is_file():
        raise RegistryIntegrityError(
            f"baseline promotion source must be a regular checkpoint file: {source_path}"
        )
    source_sha256 = file_sha256(source_path)
    # Rebuild through the canonical reconciliation path before querying. This
    # rejects conflicting rows for the same attempt identity instead of
    # accidentally treating one successful publication as sufficient.
    with open_registry(layout, BlobStore(layout.blobs)) as connection:
        run = connection.execute(
            "SELECT run_id FROM run_specs WHERE run_id = ?", [source_run_id]
        ).fetchone()
        if run is None:
            raise RegistryIntegrityError(
                f"baseline promotion source run is not registered: {source_run_id}"
            )
        eligible = connection.execute(
            "SELECT 1 FROM checkpoints AS c "
            "JOIN run_attempts AS a ON a.attempt_id = c.attempt_id "
            "WHERE a.run_id = ? AND a.engineering_status = 'succeeded' "
            "AND c.artifact_sha256 = ? LIMIT 1",
            [source_run_id, source_sha256],
        ).fetchone()
        if eligible is None:
            raise RegistryIntegrityError(
                f"baseline promotion source bytes are not a registered checkpoint of a "
                f"successful attempt for run: {source_run_id}"
            )
    return promote_and_publish_baseline(
        layout,
        promotion_id=promotion_id,
        source_run_id=source_run_id,
        source=source,
        destination=destination,
        manifest=manifest,
        validate=validate,
        decided_at=decided_at,
        expected_source_sha256=source_sha256,
    )


__all__ = ["promote_registered_run"]
