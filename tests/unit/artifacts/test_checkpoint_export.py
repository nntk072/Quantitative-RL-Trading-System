"""Checkpoint export: tensors round trip through safetensors and their typed manifest; tamper is refused."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from artifacts.checkpoint_export import export_checkpoint, load_checkpoint
from artifacts.typed_manifests import CheckpointManifest, ManifestError


def _tensors() -> dict[str, np.ndarray[Any, Any]]:
    return {
        "policy.linear.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
        "policy.linear.bias": np.array([0.1, -0.2, 0.3], dtype=np.float32),
    }


def test_export_round_trips_tensors_under_the_manifest() -> None:
    data, manifest = export_checkpoint(
        _tensors(), kind="inference_only", step=500, attempt_id="resume-1/attempt-001"
    )
    restored = load_checkpoint(data, CheckpointManifest.from_bytes(manifest.to_bytes()))
    assert set(restored) == set(_tensors())
    np.testing.assert_array_equal(
        restored["policy.linear.weight"], _tensors()["policy.linear.weight"]
    )


def test_tampered_bytes_fail_the_manifest_digest() -> None:
    data, manifest = export_checkpoint(_tensors(), kind="full_resume", step=1, attempt_id="a")
    tampered = data[:-4] + bytes(4)
    with pytest.raises(ManifestError, match="do not match"):
        load_checkpoint(tampered, manifest)


def test_metadata_that_disagrees_with_the_manifest_is_refused() -> None:
    data, _ = export_checkpoint(_tensors(), kind="full_resume", step=1, attempt_id="a")
    other = CheckpointManifest(
        kind="inference_only",
        sha256=hashlib.sha256(data).hexdigest(),
        step=1,
        attempt_id="a",
    )
    with pytest.raises(ManifestError, match="disagrees"):
        load_checkpoint(data, other)
