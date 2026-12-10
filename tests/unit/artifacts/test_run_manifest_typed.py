"""Typed run manifest record: the checkpoint fields are validated, and corrupt records are refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from artifacts.typed_manifests import ManifestError, RunManifest
from evaluation.reporting.run_manifest import write_run_manifest

DIGEST = "c" * 64


def _record(**overrides: object) -> RunManifest:
    values: dict[str, object] = {
        "manifest_version": 7,
        "seed": 3,
        "completed_steps": 1024,
        "checkpoint_path": "checkpoint.zip",
        "checkpoint_sha256": DIGEST,
        "checkpoint_kind": "full_resume",
    }
    values |= overrides
    return RunManifest(**values)  # type: ignore[arg-type]


def test_a_run_record_with_a_checkpoint_round_trips_to_identical_bytes() -> None:
    record = _record()
    data = record.to_bytes()

    assert RunManifest.from_bytes(data) == record
    assert json.loads(data)["checkpoint_kind"] == "full_resume"


def test_a_run_record_without_a_checkpoint_round_trips() -> None:
    record = _record(checkpoint_path=None, checkpoint_sha256=None, checkpoint_kind=None)
    assert RunManifest.from_bytes(record.to_bytes()) == record


@pytest.mark.parametrize(
    "overrides",
    [
        {"manifest_version": 6},
        {"seed": -1},
        {"completed_steps": True},
        {"checkpoint_kind": None},
        {"checkpoint_sha256": "not-a-digest"},
        {"checkpoint_kind": "resume_maybe"},
        {"checkpoint_path": None},
    ],
)
def test_inconsistent_or_out_of_range_fields_are_refused(overrides: dict[str, object]) -> None:
    with pytest.raises(ManifestError):
        _record(**overrides)


def test_a_corrupt_or_foreign_record_is_refused_on_read() -> None:
    data = _record().to_bytes()
    with pytest.raises(ManifestError):
        RunManifest.from_bytes(data[:-5])
    foreign = json.loads(data) | {"schema": "qrl.attempt_manifest.v1"}
    with pytest.raises(ManifestError, match="schema must be"):
        RunManifest.from_bytes(json.dumps(foreign, sort_keys=True, separators=(",", ":")).encode())
    extra = json.loads(data) | {"unexpected": 1}
    with pytest.raises(ManifestError, match="unknown fields"):
        RunManifest.from_bytes(json.dumps(extra, sort_keys=True, separators=(",", ":")).encode())
    pretty = json.dumps(json.loads(data), indent=2, sort_keys=True).encode()
    with pytest.raises(ManifestError, match="canonical"):
        RunManifest.from_bytes(pretty)


def _document(**checkpoint: Any) -> dict[str, Any]:
    block = {"path": "/run/checkpoint.zip", "sha256": DIGEST, "kind": "full_resume"} | checkpoint
    return {"manifest_version": 7, "seed": 3, "completed_steps": 10, "checkpoint": block}


def test_a_document_with_a_checkpoint_yields_its_identity_record() -> None:
    record = RunManifest.from_document(_document())

    assert record.checkpoint_kind == "full_resume"
    assert record.checkpoint_sha256 == DIGEST
    assert record.completed_steps == 10


@pytest.mark.parametrize(
    "document",
    [
        _document(kind=None),
        _document(kind="resume_maybe"),
        _document(sha256="not-a-digest"),
        _document(path=None),
        {"manifest_version": 7, "seed": 3, "completed_steps": 10},
        {"manifest_version": 7, "seed": -1, "completed_steps": 10, "checkpoint": {}},
    ],
)
def test_a_document_with_an_invalid_identity_is_refused(document: dict[str, Any]) -> None:
    with pytest.raises(ManifestError):
        RunManifest.from_document(document)


def test_the_run_writer_refuses_a_checkpoint_without_a_kind_and_writes_nothing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "run_manifest.json"

    with pytest.raises(ManifestError):
        write_run_manifest(target, _document(kind=None))
    assert not target.exists()


def test_a_full_document_with_an_unknown_or_missing_field_is_refused() -> None:
    from artifacts.typed_manifests import RUN_DOCUMENT_FIELDS, validate_run_document

    empty = {"int": 0, "str": "", "dict": {}, "list": [], "none": None}
    document: dict[str, Any] = {}
    for name, expected in RUN_DOCUMENT_FIELDS.items():
        if expected is int:
            document[name] = empty["int"]
        elif expected is str:
            document[name] = empty["str"]
        elif expected is dict:
            document[name] = empty["dict"]
        else:
            document[name] = empty["none"]
    document["manifest_version"] = 7
    document["feature_fit_scope"] = "train_mask_only"
    validate_run_document(document)

    with pytest.raises(ManifestError, match="missing"):
        validate_run_document({k: v for k, v in document.items() if k != "runtime"})
    with pytest.raises(ManifestError, match="unknown"):
        validate_run_document(document | {"extra": 1})
    with pytest.raises(ManifestError, match="wrong type"):
        validate_run_document(document | {"seed": True})
    with pytest.raises(ManifestError, match="feature_fit_scope"):
        validate_run_document(document | {"feature_fit_scope": "all_rows"})
