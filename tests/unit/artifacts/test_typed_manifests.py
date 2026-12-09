"""Typed attempt and checkpoint manifests: round-trip, canonical bytes, and refusal of corrupt input."""

from __future__ import annotations

import json
from typing import Any

import pytest

from artifacts.typed_manifests import (
    AttemptManifest,
    CheckpointManifest,
    ManifestError,
    verify_checkpoint_file,
)

DIGEST = "a" * 64


def _attempt(**overrides: Any) -> AttemptManifest:
    values: dict[str, Any] = {
        "attempt_id": "resume-1/attempt-001",
        "run_id": "run-1",
        "resume_id": "resume-1",
        "attempt_number": 1,
        "engineering_status": "succeeded",
        "scientific_outcome": "not_evaluated",
        "config_sha256": DIGEST,
        "code_identity": "sha256:" + "b" * 64,
    }
    values |= overrides
    return AttemptManifest(**values)


def test_attempt_manifest_round_trips_to_identical_canonical_bytes() -> None:
    manifest = _attempt()
    data = manifest.to_bytes()

    assert AttemptManifest.from_bytes(data) == manifest
    assert manifest.sha256() == AttemptManifest.from_bytes(data).sha256()


def test_checkpoint_manifest_round_trips_and_names_its_kind() -> None:
    manifest = CheckpointManifest(
        kind="inference_only", sha256=DIGEST, step=7, attempt_id="resume-1/attempt-001"
    )

    assert CheckpointManifest.from_bytes(manifest.to_bytes()) == manifest
    assert json.loads(manifest.to_bytes())["kind"] == "inference_only"


def test_checkpoint_bytes_are_checked_against_the_manifest_digest() -> None:
    payload = b"weights"
    import hashlib

    manifest = CheckpointManifest(
        kind="full_resume",
        sha256=hashlib.sha256(payload).hexdigest(),
        step=1,
        attempt_id="resume-1/attempt-001",
    )
    verify_checkpoint_file(manifest, payload)
    with pytest.raises(ManifestError, match="do not match"):
        verify_checkpoint_file(manifest, b"tampered")


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (b"not json", "not valid UTF-8 JSON"),
        (b"[]", "must be a JSON object"),
        (b'{"schema": "other.v1"}', "schema must be"),
    ],
)
def test_malformed_documents_are_refused(document: bytes, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        AttemptManifest.from_bytes(document)


def test_a_missing_or_unknown_field_is_refused() -> None:
    payload = json.loads(_attempt().to_bytes())
    del payload["run_id"]
    with pytest.raises(ManifestError, match="missing fields"):
        AttemptManifest.from_bytes(json.dumps(payload).encode())

    payload = json.loads(_attempt().to_bytes())
    payload["extra"] = 1
    with pytest.raises(ManifestError, match="unknown fields"):
        AttemptManifest.from_bytes(json.dumps(payload).encode())


@pytest.mark.parametrize(
    "overrides",
    [
        {"engineering_status": "running"},
        {"scientific_outcome": "positive"},
        {"config_sha256": "A" * 64},
        {"config_sha256": "abc"},
        {"attempt_number": 0},
        {"attempt_number": True},
        {"run_id": " "},
    ],
)
def test_invalid_values_are_refused_at_construction(overrides: dict[str, Any]) -> None:
    with pytest.raises(ManifestError):
        _attempt(**overrides)


def test_a_non_canonical_but_valid_document_is_refused() -> None:
    manifest = _attempt()
    pretty = json.dumps(json.loads(manifest.to_bytes()), indent=2).encode()

    with pytest.raises(ManifestError, match="canonical"):
        AttemptManifest.from_bytes(pretty)


def test_an_unknown_checkpoint_kind_is_refused() -> None:
    with pytest.raises(ManifestError, match="kind must be one of"):
        CheckpointManifest(kind="maybe", sha256=DIGEST, step=1, attempt_id="a")
