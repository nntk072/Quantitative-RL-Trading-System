"""Typed manifest coverage: checkpoint manifest digest, canonical-form refusal, and run document version check."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from artifacts.typed_manifests import (
    CHECKPOINT_SCHEMA,
    RUN_DOCUMENT_FIELDS,
    RUN_MANIFEST_VERSION,
    CheckpointManifest,
    ManifestError,
    validate_run_document,
)

_DIGEST = "ab" * 32


def _checkpoint() -> CheckpointManifest:
    return CheckpointManifest(kind="full_resume", sha256=_DIGEST, step=3, attempt_id="attempt-1")


def test_checkpoint_manifest_digest_is_sha256_of_canonical_bytes() -> None:
    manifest = _checkpoint()

    assert manifest.sha256_of_manifest() == hashlib.sha256(manifest.to_bytes()).hexdigest()


def test_checkpoint_manifest_refuses_non_canonical_bytes() -> None:
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "kind": "full_resume",
        "sha256": _DIGEST,
        "step": 3,
        "attempt_id": "attempt-1",
    }
    pretty = json.dumps(payload, indent=2).encode("utf-8")

    with pytest.raises(ManifestError, match="not in canonical form"):
        CheckpointManifest.from_bytes(pretty)


def _run_document() -> dict[str, Any]:
    document: dict[str, Any] = {}
    for name, expected in RUN_DOCUMENT_FIELDS.items():
        if name == "manifest_version":
            document[name] = RUN_MANIFEST_VERSION
        elif name == "feature_fit_scope":
            document[name] = "train_mask_only"
        elif name in ("seed", "completed_steps"):
            document[name] = 0
        elif name == "repository":
            document[name] = "repo"
        elif isinstance(expected, tuple):
            document[name] = None
        else:
            document[name] = {}
    return document


def test_run_document_with_previous_manifest_version_is_refused() -> None:
    document = _run_document()
    validate_run_document(document)
    document["manifest_version"] = RUN_MANIFEST_VERSION - 1

    with pytest.raises(ManifestError, match=f"manifest_version must be {RUN_MANIFEST_VERSION}"):
        validate_run_document(document)
