from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from market_data.contracts import FinalizedCaptureIdentity


def _write_capture_manifest(directory: Path, payload: bytes = b"synthetic capture") -> Path:
    directory.mkdir()
    (directory / "raw.dbn").write_bytes(payload)
    manifest_path = directory / "capture.json"
    manifest_path.write_text(
        json.dumps(
            {
                "capture_state": "closed",
                "source_capture_identity": {
                    "schema_version": "source-capture-identity.v1",
                    "state": "closed",
                    "raw_payload_path": "raw.dbn",
                    "raw_sha256": hashlib.sha256(payload).hexdigest(),
                    "raw_size_bytes": len(payload),
                    "request_sha256": hashlib.sha256(b"request").hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_failed_capture_manifest_has_no_resolvable_final_identity(tmp_path: Path) -> None:
    manifest_path = tmp_path / "failed-capture.json"
    manifest_path.write_text(json.dumps({"capture_state": "failed"}), encoding="utf-8")

    with pytest.raises(ValueError, match="lacks source_capture_identity"):
        FinalizedCaptureIdentity.from_manifest(manifest_path)


def test_capture_identity_rejects_manifest_mutation_after_resolution(tmp_path: Path) -> None:
    manifest_path = _write_capture_manifest(tmp_path / "capture")
    identity = FinalizedCaptureIdentity.from_manifest(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["source_capture_identity"]["request_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest changed after identity resolution"):
        identity.verify()


def test_capture_identity_rejects_payload_symlink_escape(tmp_path: Path) -> None:
    manifest_path = _write_capture_manifest(tmp_path / "capture")
    outside_payload = tmp_path / "outside.dbn"
    outside_payload.write_bytes((tmp_path / "capture" / "raw.dbn").read_bytes())
    (tmp_path / "capture" / "raw.dbn").unlink()
    (tmp_path / "capture" / "raw.dbn").symlink_to(outside_payload)
    identity = FinalizedCaptureIdentity.from_manifest(manifest_path)

    with pytest.raises(ValueError, match="escapes capture directory"):
        identity.verify()


def test_capture_identity_metadata_rejects_empty_payload_path(tmp_path: Path) -> None:
    identity = FinalizedCaptureIdentity.from_manifest(_write_capture_manifest(tmp_path / "capture"))
    metadata = identity.to_metadata()
    metadata["raw_payload_path"] = ""

    with pytest.raises(ValueError, match="invalid source capture identity fields"):
        FinalizedCaptureIdentity.validate_metadata(
            metadata,
            raw_sha256=identity.raw_sha256,
            request_sha256=identity.request_sha256,
        )
