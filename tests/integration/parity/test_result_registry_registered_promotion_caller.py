"""The run workflow admits baseline promotion only from a registered successful run."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from artifacts.identity import file_sha256
from artifacts.promotion import BaselineValidation, StatisticalGate
from experiments.registry.checkpoint_completion import record_checkpoint
from experiments.registry.publish import attempt_rows, publish_baseline_promotion, publish_rows
from experiments.registry.records import RegistryIntegrityError, RegistryLayout
from experiments.registry.run_completion import record_run_completion
from experiments.runs import promotion
from tests.integration.parity import result_registry_support as support


def _valid_baseline_validation(_path: Path) -> BaselineValidation:
    return BaselineValidation("synthetic-validation", ("fixture-check",), StatisticalGate(1.0))


def test_promotion_caller_requires_registered_success_and_delegates_idempotent_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    identity = variant.run_identity(1)
    root = tmp_path / "registry"
    source = tmp_path / "candidate"
    source.write_bytes(b"synthetic checkpoint")

    with pytest.raises(RegistryIntegrityError, match="not registered"):
        promotion.promote_registered_run(
            root,
            promotion_id="p" * 64,
            source_run_id=identity.run_id,
            source=source,
            destination=tmp_path / "baseline",
            manifest=None,  # type: ignore[arg-type]
            validate=_valid_baseline_validation,
            decided_at="2026-01-01T00:00:00Z",
        )

    record_run_completion(
        root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    _publish_checkpoint(root, identity, source)
    expected = object()

    def publish(layout: object, **kwargs: object) -> object:
        assert layout.root == root  # type: ignore[attr-defined]
        assert kwargs["source_run_id"] == identity.run_id
        assert kwargs["expected_source_sha256"] == file_sha256(source)
        return expected

    monkeypatch.setattr(promotion, "promote_and_publish_baseline", publish)
    result = promotion.promote_registered_run(
        root,
        promotion_id="p" * 64,
        source_run_id=identity.run_id,
        source=source,
        destination=tmp_path / "baseline",
        manifest=None,  # type: ignore[arg-type]
        validate=_valid_baseline_validation,
        decided_at="2026-01-01T00:00:00Z",
    )
    assert result is expected


def test_promotion_caller_reconciles_conflicting_attempt_rows_before_admission(
    tmp_path: Path,
) -> None:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    identity = variant.run_identity(1)
    root = tmp_path / "registry"
    source = tmp_path / "candidate"
    source.write_bytes(b"synthetic checkpoint")
    record_run_completion(
        root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    _publish_checkpoint(root, identity, source)
    conflict = attempt_rows(
        BlobStore(RegistryLayout(root).blobs),
        identity=identity,
        attempt_number=1,
        engineering_status="failed",
        config_bytes=b"{}",
        failure_reason="conflicting retry record",
    )
    publish_rows(RegistryLayout(root), "synthetic-conflict", conflict)

    with pytest.raises(RegistryIntegrityError, match="stated differently twice"):
        promotion.promote_registered_run(
            root,
            promotion_id="p" * 64,
            source_run_id=identity.run_id,
            source=source,
            destination=tmp_path / "baseline",
            manifest=None,  # type: ignore[arg-type]
            validate=_valid_baseline_validation,
            decided_at="2026-01-01T00:00:00Z",
        )


def test_promotion_caller_rejects_source_bytes_not_bound_to_registered_checkpoint(
    tmp_path: Path,
) -> None:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    identity = variant.run_identity(1)
    root = tmp_path / "registry"
    source = tmp_path / "candidate"
    source.write_bytes(b"registered synthetic checkpoint")
    record_run_completion(
        root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    _publish_checkpoint(root, identity, source)
    source.write_bytes(b"unregistered altered bytes")

    with pytest.raises(
        RegistryIntegrityError, match="source bytes are not a registered checkpoint"
    ):
        promotion.promote_registered_run(
            root,
            promotion_id="p" * 64,
            source_run_id=identity.run_id,
            source=source,
            destination=tmp_path / "baseline",
            manifest=None,  # type: ignore[arg-type]
            validate=_valid_baseline_validation,
            decided_at="2026-01-01T00:00:00Z",
        )


def test_registry_promotion_replay_is_idempotent_for_registered_run(tmp_path: Path) -> None:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    identity = variant.run_identity(1)
    layout = RegistryLayout(tmp_path / "registry")
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )

    decision_id = "q" * 64
    first = publish_baseline_promotion(
        layout,
        promotion_id=decision_id,
        source_run_id=identity.run_id,
        manifest_bytes=b'{"candidate":"synthetic"}',
        validation_evidence_bytes=b'{"accepted":false,"reason":"synthetic gate block"}',
        status="blocked",
        decided_at="2026-01-01T00:00:00Z",
    )
    replay = publish_baseline_promotion(
        layout,
        promotion_id=decision_id,
        source_run_id=identity.run_id,
        manifest_bytes=b'{"candidate":"synthetic"}',
        validation_evidence_bytes=b'{"accepted":false,"reason":"synthetic gate block"}',
        status="blocked",
        decided_at="2026-01-01T00:00:00Z",
    )
    assert replay == first


def _publish_checkpoint(root: Path, identity: object, source: Path) -> None:
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    record_checkpoint(
        root,
        identity=identity,  # type: ignore[arg-type]
        attempt_number=1,
        manifest={
            "checkpoint": {"kind": "inference_only", "sha256": sha256},
            "completed_steps": 7,
        },
        checkpoint_path=source,
    )
