"""Persistence of the native execution run manifest through the artifact contracts (NATIVE-EXECUTION).

The manifest is produced by ``qrl_native.ExecutionEngine.manifest_json`` as canonical JSON. It is
stored as a content-addressed blob (``artifacts.blobs.BlobStore``), referenced from a run-level
record written atomically (``artifacts.atomic.write_json_atomic``), and the run tree carries a file
index (``artifacts.integrity``). The tests verify that a reader can recover the manifest from the
reference, that the digest detects a changed assumption, and that the index detects tampering.
The run workflow that calls this path is owned by ARTIFACT-STORE and is not wired here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from artifacts.atomic import write_json_atomic
from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactChecksumError, verify_file_index, write_file_index
from tests.unit.native_execution.differential_cases import build_cases

qrl_native = pytest.importorskip("qrl_native")

MANIFEST_MEDIA_TYPE = "application/json"
RUN_RECORD = "execution_manifest.json"


def _engine_manifest(config: dict[str, Any]) -> str:
    manifest: str = qrl_native.ExecutionEngine(config).manifest_json()
    return manifest


def _persist(run_dir: Path, store: BlobStore, manifest_text: str) -> dict[str, Any]:
    ref = store.put_bytes(manifest_text.encode("utf-8"), media_type=MANIFEST_MEDIA_TYPE)
    record = {
        "schema_version": 1,
        "semantics_version": qrl_native.execution_semantics_version(),
        "manifest": {"key": ref.key, "media_type": ref.media_type, "sha256": ref.sha256},
    }
    write_json_atomic(run_dir / RUN_RECORD, record, default=None)
    write_file_index(run_dir)
    return record


def _read_back(run_dir: Path, store: BlobStore) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((run_dir / RUN_RECORD).read_text(encoding="utf-8"))
    sha = str(record["manifest"]["sha256"])
    payload = store.path_for(sha).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ArtifactChecksumError(f"manifest blob {sha} does not match its digest")
    manifest: dict[str, Any] = json.loads(payload.decode("utf-8"))
    return manifest


def test_manifest_round_trips_through_the_blob_store_and_run_record(tmp_path: Path) -> None:
    config = build_cases()[0]["config"]
    manifest_text = _engine_manifest(config)
    run_dir = tmp_path / "run"
    store = BlobStore(tmp_path / "blobs")
    record = _persist(run_dir, store, manifest_text)
    assert record["manifest"]["sha256"] == hashlib.sha256(manifest_text.encode()).hexdigest()
    assert _read_back(run_dir, store) == json.loads(manifest_text)
    assert verify_file_index(run_dir)


def test_storing_the_same_manifest_twice_is_idempotent(tmp_path: Path) -> None:
    manifest_text = _engine_manifest(build_cases()[0]["config"])
    store = BlobStore(tmp_path / "blobs")
    first = store.put_bytes(manifest_text.encode(), media_type=MANIFEST_MEDIA_TYPE)
    second = store.put_bytes(manifest_text.encode(), media_type=MANIFEST_MEDIA_TYPE)
    assert first == second


def test_a_changed_execution_assumption_changes_the_digest(tmp_path: Path) -> None:
    base = build_cases()[0]["config"]
    changed = {**base, "market_slippage_ticks": base["market_slippage_ticks"] + 1}
    store = BlobStore(tmp_path / "blobs")
    base_ref = store.put_bytes(_engine_manifest(base).encode(), media_type=MANIFEST_MEDIA_TYPE)
    changed_ref = store.put_bytes(
        _engine_manifest(changed).encode(), media_type=MANIFEST_MEDIA_TYPE
    )
    assert base_ref.sha256 != changed_ref.sha256


def test_tampered_manifest_blob_is_refused_on_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    store = BlobStore(tmp_path / "blobs")
    _persist(run_dir, store, _engine_manifest(build_cases()[0]["config"]))
    record: dict[str, Any] = json.loads((run_dir / RUN_RECORD).read_text(encoding="utf-8"))
    blob = store.path_for(record["manifest"]["sha256"])
    blob.chmod(0o644)
    blob.write_bytes(blob.read_bytes().replace(b"liquidate", b"leave_open"))
    with pytest.raises(ArtifactChecksumError):
        _read_back(run_dir, store)


def test_run_tree_index_detects_a_modified_run_record(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    store = BlobStore(tmp_path / "blobs")
    _persist(run_dir, store, _engine_manifest(build_cases()[0]["config"]))
    (run_dir / RUN_RECORD).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_file_index(run_dir)
