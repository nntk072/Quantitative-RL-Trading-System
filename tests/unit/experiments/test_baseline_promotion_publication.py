"""Publication contracts for baseline promotion decisions."""

import json
from pathlib import Path

import pytest

from artifacts.identity import file_sha256
from artifacts.manifest import ArtifactManifest
from artifacts.promotion import BaselineValidation, StatisticalGate, promote_to_baseline
from artifacts.retention import RetentionClass
from experiments.registry.publish import (
    promote_and_publish_baseline,
    publish_baseline_promotion,
    publish_rows,
)
from experiments.registry.records import (
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    list_publication_files,
    parse_publication,
)

RUN_ID = "a" * 64


def _layout(tmp_path: Path) -> RegistryLayout:
    layout = RegistryLayout(tmp_path / "registry")
    publish_rows(
        layout,
        "run-planner",
        {
            "run_specs": [
                {
                    "run_id": RUN_ID,
                    "design_id": "design-1",
                    "seed": 1,
                    "resume_id": "b" * 64,
                    "variant_names": '["candidate"]',
                    "implementation_digests": "{}",
                }
            ]
        },
    )
    return layout


def _publish(layout: RegistryLayout, **over: object):
    values: dict[str, object] = {
        "promotion_id": "promotion-1",
        "source_run_id": RUN_ID,
        "manifest_bytes": b'{"artifact":"candidate"}',
        "validation_evidence_bytes": b'{"validation":"blocked"}',
        "status": "blocked",
        "decided_at": "2026-12-19T00:00:00Z",
    }
    values.update(over)
    return publish_baseline_promotion(layout, **values)  # type: ignore[arg-type]


def test_promotion_publication_records_role_refs_and_blocked_decision(tmp_path: Path) -> None:
    publication = _publish(_layout(tmp_path))
    assert publication.tables["baseline_promotions"][0]["status"] == "blocked"
    assert len(publication.tables["artifact_refs"]) == 2


def test_exact_promotion_replay_is_idempotent(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    first = _publish(layout)
    second = _publish(layout)
    assert first.tables == second.tables
    assert first.digest() == second.digest()


def test_conflicting_promotion_identity_is_rejected(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    _publish(layout)
    with pytest.raises(RegistryIntegrityError, match="requires promote_and_publish_baseline"):
        _publish(layout, status="promoted")


def test_successful_validation_is_required_for_promoted_status(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    source = tmp_path / "candidate"
    source.write_text("candidate", encoding="utf-8")
    expected_source_sha256 = file_sha256(source)
    destination = tmp_path / "baseline" / "candidate"
    manifest = ArtifactManifest(
        kind="model",
        artifact_id="model:candidate",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:parent",),
        provenance={"source_revision": "revision-1"},
    )

    def validate(_: Path) -> BaselineValidation:
        return BaselineValidation("validate", ("integrity",), StatisticalGate(0.99))

    publication = promote_and_publish_baseline(
        layout,
        promotion_id="promotion-validated",
        source_run_id=RUN_ID,
        source=source,
        destination=destination,
        manifest=manifest,
        validate=validate,
        decided_at="2026-12-19T00:00:00Z",
        expected_source_sha256=expected_source_sha256,
    )
    assert publication.tables["baseline_promotions"][0]["status"] == "promoted"
    replay = promote_and_publish_baseline(
        layout,
        promotion_id="promotion-validated",
        source_run_id=RUN_ID,
        source=source,
        destination=destination,
        manifest=manifest,
        validate=validate,
        decided_at="2026-12-19T00:00:00Z",
        expected_source_sha256=expected_source_sha256,
    )
    assert replay.digest() == publication.digest()

    source.write_text("changed candidate", encoding="utf-8")
    with pytest.raises(RegistryConflictError, match="destination conflicts"):
        promote_and_publish_baseline(
            layout,
            promotion_id="promotion-validated",
            source_run_id=RUN_ID,
            source=source,
            destination=destination,
            manifest=manifest,
            validate=validate,
            decided_at="2026-12-19T00:00:00Z",
            expected_source_sha256=file_sha256(source),
        )
    other_source = tmp_path / "other-candidate"
    other_source.write_text("different", encoding="utf-8")
    with pytest.raises(RegistryConflictError, match="destination conflicts"):
        promote_and_publish_baseline(
            layout,
            promotion_id="promotion-validated",
            source_run_id=RUN_ID,
            source=other_source,
            destination=destination,
            manifest=manifest,
            validate=validate,
            decided_at="2026-12-19T00:00:00Z",
        )


def test_existing_destination_revalidates_and_rejects_forged_stored_gate_evidence(
    tmp_path: Path,
) -> None:
    layout = _layout(tmp_path)
    source = tmp_path / "candidate"
    source.write_text("candidate", encoding="utf-8")
    destination = tmp_path / "baseline" / "candidate"
    manifest = ArtifactManifest(
        kind="model",
        artifact_id="model:candidate",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:parent",),
        provenance={"source_revision": "revision-1"},
    )

    def validate(_: Path) -> BaselineValidation:
        return BaselineValidation("validate", ("integrity",), StatisticalGate(0.99))

    promote_to_baseline(
        source,
        destination,
        manifest,
        validate=validate,
        require_statistical_gate=True,
    )
    manifest_path = destination / "manifest.json"
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = stored["provenance"]["promotion"]["validation"]
    evidence["checks"] = ["forged check"]
    evidence["statistical_gate"]["deflated_sharpe_prob"] = 1.0
    manifest_path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(RegistryIntegrityError, match="stored validation evidence differs"):
        promote_and_publish_baseline(
            layout,
            promotion_id="forged-evidence",
            source_run_id=RUN_ID,
            source=source,
            destination=destination,
            manifest=manifest,
            validate=validate,
            decided_at="2026-12-19T00:00:00Z",
        )

    assert not any(
        row["promotion_id"] == "forged-evidence"
        for digest, path in list_publication_files(layout)
        for row in parse_publication(path.read_bytes(), digest=digest).tables.get(
            "baseline_promotions", ()
        )
    )


def test_failed_validation_cannot_publish_promoted_status(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    source = tmp_path / "candidate"
    source.write_text("candidate", encoding="utf-8")
    manifest = ArtifactManifest(
        kind="model",
        artifact_id="model:candidate",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:parent",),
        provenance={"source_revision": "revision-1"},
    )

    def validate(_: Path) -> BaselineValidation:
        raise ValueError("candidate failed validation")

    with pytest.raises(ValueError, match="failed validation"):
        promote_and_publish_baseline(
            layout,
            promotion_id="promotion-failed",
            source_run_id=RUN_ID,
            source=source,
            destination=tmp_path / "baseline" / "candidate",
            manifest=manifest,
            validate=validate,
            decided_at="2026-12-19T00:00:00Z",
        )


def test_missing_source_run_fails_closed(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    with pytest.raises(RegistryIntegrityError, match="source run is not registered"):
        _publish(layout)
