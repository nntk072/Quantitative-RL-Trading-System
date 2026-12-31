"""Immutable baseline promotion decisions and validated artifact promotion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from artifacts import payload_sha256
from artifacts.blobs import BlobStore
from artifacts.manifest import ArtifactManifest
from artifacts.promotion import (
    BaselineValidation,
    StatisticalGate,
    Validator,
    promote_to_baseline,
)

from .records import (
    Publication,
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    _artifact_row,
    list_publication_files,
    parse_publication,
    publication_from_rows,
    store_publication,
)

BASELINE_MANIFEST_MEDIA_TYPE = "application/vnd.qrl.artifact-manifest+json"
BASELINE_VALIDATION_MEDIA_TYPE = "application/vnd.qrl.baseline-validation+json"


def publish_baseline_promotion(
    layout: RegistryLayout,
    *,
    promotion_id: str,
    source_run_id: str,
    manifest_bytes: bytes,
    validation_evidence_bytes: bytes,
    status: str,
    decided_at: str,
    producer: str = "baseline-promotion",
) -> Publication:
    """Publish an immutable baseline decision linked to a registered source run.

    Repeating the same promotion identity and values is idempotent. A reused
    promotion id with different values is rejected. Rejections and blocked
    decisions are retained as registry outcomes.

    Args:
        layout: Registry layout.
        promotion_id: Stable identity for this decision.
        source_run_id: Registered run that produced the candidate.
        manifest_bytes: Exact immutable manifest bytes.
        validation_evidence_bytes: Exact immutable validation evidence bytes.
        status: One of the registry promotion statuses.
        decided_at: Decision timestamp.
        producer: Publication producer label.

    Returns:
        The stored canonical publication.

    Raises:
        RegistryIntegrityError: If source run is absent or stored publications are invalid.
        RegistryConflictError: If the promotion id already names a different decision.
    """
    if status == "promoted":
        raise RegistryIntegrityError(
            "promoted status requires promote_and_publish_baseline validation"
        )
    return _publish_baseline_promotion(
        layout,
        promotion_id=promotion_id,
        source_run_id=source_run_id,
        manifest_bytes=manifest_bytes,
        validation_evidence_bytes=validation_evidence_bytes,
        status=status,
        decided_at=decided_at,
        producer=producer,
    )


def _publish_baseline_promotion(
    layout: RegistryLayout,
    *,
    promotion_id: str,
    source_run_id: str,
    manifest_bytes: bytes,
    validation_evidence_bytes: bytes,
    status: str,
    decided_at: str,
    producer: str,
) -> Publication:
    """Publish a baseline promotion decision and its manifest and evidence blobs.

    Scans existing publications to verify the source run and reconcile any
    prior decision. Replays an identical decision by returning its publication;
    a new decision stores both blobs and publishes their references.

    Args:
        layout: Registry paths for publication and blob storage.
        promotion_id: Stable identifier for this promotion decision.
        source_run_id: Registered run being promoted.
        manifest_bytes: Serialized artifact manifest.
        validation_evidence_bytes: Serialized validation and gate evidence.
        status: Promotion decision status.
        decided_at: Timestamp recorded for the decision.
        producer: Publication producer label.

    Returns:
        The stored or newly published decision.

    Raises:
        RegistryIntegrityError: If the source run is missing, blob roles collide,
            or a previously published decision disappears during replay.
        RegistryConflictError: If existing promotion rows or the requested
            decision conflict.
    """
    existing_promotions: dict[str, dict[str, Any]] = {}
    source_found = False
    for digest, path in list_publication_files(layout):
        publication = parse_publication(path.read_bytes(), digest=digest)
        source_found |= any(
            row["run_id"] == source_run_id for row in publication.tables.get("run_specs", ())
        )
        for row in publication.tables.get("baseline_promotions", ()):
            previous = existing_promotions.setdefault(row["promotion_id"], row)
            if previous != row:
                raise RegistryConflictError(
                    f"baseline promotion {row['promotion_id']} has conflicting published rows"
                )
    if not source_found:
        raise RegistryIntegrityError(
            f"baseline promotion source run is not registered: {source_run_id}"
        )
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    evidence_digest = hashlib.sha256(validation_evidence_bytes).hexdigest()
    if manifest_digest == evidence_digest:
        raise RegistryIntegrityError(
            "baseline manifest and validation evidence must have distinct roles"
        )
    row = {
        "promotion_id": promotion_id,
        "source_run_id": source_run_id,
        "artifact_manifest_sha256": manifest_digest,
        "validation_evidence_sha256": evidence_digest,
        "status": status,
        "decided_at": decided_at,
    }
    previous_promotion = existing_promotions.get(promotion_id)
    if previous_promotion is not None and previous_promotion != row:
        raise RegistryConflictError(
            f"baseline promotion {promotion_id} conflicts with its prior decision"
        )
    if previous_promotion is not None:
        for digest, path in list_publication_files(layout):
            publication = parse_publication(path.read_bytes(), digest=digest)
            if any(
                item["promotion_id"] == promotion_id
                for item in publication.tables.get("baseline_promotions", ())
            ):
                return publication
        raise RegistryIntegrityError(f"baseline promotion {promotion_id} disappeared during replay")
    publication_from_rows(producer, {"baseline_promotions": [row]})
    blobs = BlobStore(layout.blobs)
    manifest_ref = blobs.put_bytes(manifest_bytes, media_type=BASELINE_MANIFEST_MEDIA_TYPE)
    evidence_ref = blobs.put_bytes(
        validation_evidence_bytes, media_type=BASELINE_VALIDATION_MEDIA_TYPE
    )
    refs = [
        _artifact_row(blobs, manifest_ref.sha256, BASELINE_MANIFEST_MEDIA_TYPE),
        _artifact_row(blobs, evidence_ref.sha256, BASELINE_VALIDATION_MEDIA_TYPE),
    ]
    publication = publication_from_rows(
        producer,
        {"artifact_refs": refs, "baseline_promotions": [row]},
    )
    store_publication(layout, publication)
    return publication


def promote_and_publish_baseline(
    layout: RegistryLayout,
    *,
    promotion_id: str,
    source_run_id: str,
    source: str | Path,
    destination: str | Path,
    manifest: ArtifactManifest,
    validate: Validator,
    decided_at: str,
    expected_source_sha256: str | None = None,
    producer: str = "baseline-promotion",
) -> Publication:
    """Validate and promote an artifact, then publish its manifest and gate evidence.

    The registry receives ``promoted`` only after the artifact owner completes
    validation and writes a destination manifest containing accepted evidence.

    Args:
        layout: Registry paths for publication and blob storage.
        promotion_id: Stable identifier for this promotion decision.
        source_run_id: Registered run associated with the candidate artifact.
        source: Candidate artifact path to promote.
        destination: Baseline destination path for the promoted artifact.
        manifest: Expected artifact manifest used to validate an existing
            destination or to promote a new one.
        validate: Artifact validation callback invoked during promotion.
        decided_at: Timestamp recorded for the promotion decision.
        expected_source_sha256: Optional source digest bound by the caller to a registered run
            artifact. When present, it is checked against staged and existing baseline payloads.
        producer: Publication producer label.

    Returns:
        The stored or newly published baseline promotion decision.
    """
    promoted_path = Path(destination).resolve()
    if promoted_path.exists():
        stored_manifest = ArtifactManifest.read(promoted_path / "manifest.json")
        stored_data = stored_manifest.to_dict()
        requested_data = manifest.to_dict()
        stored_promotion = stored_data["provenance"].pop("promotion", None)
        if (
            stored_data != requested_data
            or not isinstance(stored_promotion, dict)
            or stored_promotion.get("source") != str(Path(source).resolve())
            or stored_promotion.get("validator") != f"{validate.__module__}.{validate.__qualname__}"
            or (
                expected_source_sha256 is not None
                and stored_promotion.get("source_sha256") != expected_source_sha256
            )
        ):
            raise RegistryConflictError(
                "existing baseline destination conflicts with requested promotion"
            )
        payload = promoted_path / "payload"
        if not payload.exists() or payload_sha256(payload) != stored_promotion.get(
            "payload_sha256"
        ):
            raise RegistryIntegrityError(
                "existing baseline destination payload does not match its manifest"
            )
        stored_validation = stored_promotion.get("validation")
        if not isinstance(stored_validation, dict):
            raise RegistryIntegrityError(
                "existing baseline destination has malformed validation evidence"
            )
        payload_digest = payload_sha256(payload)
        try:
            replayed_validation = validate(payload)
        except Exception as exc:
            raise RegistryIntegrityError(
                "existing baseline destination failed validation replay"
            ) from exc
        if not isinstance(replayed_validation, BaselineValidation):
            raise RegistryIntegrityError(
                "existing baseline destination validator returned invalid evidence"
            )
        if payload_sha256(payload) != payload_digest:
            raise RegistryIntegrityError(
                "existing baseline destination validator modified the payload"
            )
        if replayed_validation.to_dict() != stored_validation:
            raise RegistryIntegrityError(
                "existing baseline destination stored validation evidence differs from replay"
            )
    else:
        promoted_path = promote_to_baseline(
            source,
            promoted_path,
            manifest,
            validate=validate,
            require_statistical_gate=True,
            expected_source_sha256=expected_source_sha256,
        )
    manifest_bytes = (promoted_path / "manifest.json").read_bytes()
    stored_manifest = ArtifactManifest.read(promoted_path / "manifest.json")
    promotion = stored_manifest.provenance.get("promotion")
    evidence = promotion.get("validation") if isinstance(promotion, dict) else None
    if not isinstance(evidence, dict) or evidence.get("accepted") is not True:
        raise RegistryIntegrityError("validated promotion manifest has malformed gate evidence")
    try:
        if not isinstance(evidence.get("checks"), list) or not all(
            isinstance(check, str) for check in evidence["checks"]
        ):
            raise TypeError("validation checks must be a list of strings")
        validation = BaselineValidation(
            command=evidence["command"],
            checks=tuple(evidence["checks"]),
            statistical_gate=None,
        )
        gate = evidence["statistical_gate"]
        if not isinstance(gate, dict):
            raise TypeError("statistical gate must be an object")
        StatisticalGate(**gate).validate()
        if not validation.checks:
            raise ValueError("validation checks are empty")
        evidence_bytes = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    except (KeyError, TypeError, ValueError) as exc:
        raise RegistryIntegrityError(
            "validated promotion manifest has malformed gate evidence"
        ) from exc
    return _publish_baseline_promotion(
        layout,
        promotion_id=promotion_id,
        source_run_id=source_run_id,
        manifest_bytes=manifest_bytes,
        validation_evidence_bytes=evidence_bytes,
        status="promoted",
        decided_at=decided_at,
        producer=producer,
    )
