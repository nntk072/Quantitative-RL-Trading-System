from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

from artifacts import (
    ArtifactManifest,
    BaselineValidation,
    RetentionClass,
    payload_sha256,
    promote_to_baseline,
)


def _baseline_manifest() -> ArtifactManifest:
    return ArtifactManifest(
        kind="evaluation",
        artifact_id="evaluation:abc123",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:seed42",),
        provenance={"source_revision": "abc123"},
    )


def test_validated_promotion_copies_directory_and_writes_manifest(tmp_path: Path) -> None:
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "metrics.json").write_text('{"net_return": 0.12}\n', encoding="utf-8")
    destination = tmp_path / "baseline" / "candidate-v1"
    validated: list[Path] = []

    def validate(path: Path) -> BaselineValidation:
        assert json.loads((path / "metrics.json").read_text(encoding="utf-8"))["net_return"] > 0
        validated.append(path)
        return BaselineValidation("validate-candidate", ("net_return",))

    result = promote_to_baseline(source, destination, _baseline_manifest(), validate=validate)

    assert result == destination
    assert len(validated) == 1
    assert validated[0].name == "payload"
    assert not validated[0].exists()
    assert (destination / "payload" / "metrics.json").read_bytes() == (
        source / "metrics.json"
    ).read_bytes()
    stored = ArtifactManifest.read(destination / "manifest.json")
    assert stored.artifact_id == "evaluation:abc123"
    assert stored.parents == ("run:seed42",)
    assert stored.retention is RetentionClass.BASELINE_PROMOTABLE
    promotion = stored.provenance["promotion"]
    assert promotion["source"] == str(source.resolve())
    assert len(promotion["payload_sha256"]) == 64
    assert promotion["validator"] == f"{validate.__module__}.{validate.__qualname__}"
    assert promotion["validation"] == {
        "accepted": True,
        "command": "validate-candidate",
        "checks": ["net_return"],
    }


def test_validated_promotion_accepts_a_single_file(tmp_path: Path) -> None:
    source = tmp_path / "metrics.json"
    source.write_text('{"net_return": 0.12}\n', encoding="utf-8")
    destination = tmp_path / "baseline" / "metrics-v1"

    def validate(path: Path) -> BaselineValidation:
        assert path.is_file()
        assert json.loads(path.read_text(encoding="utf-8"))["net_return"] > 0
        return BaselineValidation("validate-metrics", ("net_return",))

    promote_to_baseline(source, destination, _baseline_manifest(), validate=validate)

    assert (destination / "payload").is_file()
    assert (destination / "payload").read_bytes() == source.read_bytes()


def test_promotion_checks_expected_source_digest_on_staged_payload(tmp_path: Path) -> None:
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"registered checkpoint")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "baseline" / "candidate"
    validated: list[Path] = []

    def validate(path: Path) -> BaselineValidation:
        validated.append(path)
        return BaselineValidation("validate-checkpoint", ("checkpoint bytes",))

    promote_to_baseline(
        source,
        destination,
        _baseline_manifest(),
        validate=validate,
        expected_source_sha256=expected,
    )

    assert len(validated) == 1
    stored = ArtifactManifest.read(destination / "manifest.json")
    assert stored.provenance["promotion"]["source_sha256"] == expected


def test_promotion_rejects_expected_source_digest_mismatch_before_validation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"changed after registration")
    destination = tmp_path / "baseline" / "candidate"
    validator_called = False

    def validate(_: Path) -> BaselineValidation:
        nonlocal validator_called
        validator_called = True
        return BaselineValidation("validate-checkpoint", ("checkpoint bytes",))

    with pytest.raises(ValueError, match="expected source SHA-256"):
        promote_to_baseline(
            source,
            destination,
            _baseline_manifest(),
            validate=validate,
            expected_source_sha256="0" * 64,
        )

    assert not validator_called
    assert not destination.exists()


def test_existing_promotion_destination_must_match_expected_source_digest(
    tmp_path: Path,
) -> None:
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"registered checkpoint")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "baseline"
    destination.mkdir()
    (destination / "payload").write_bytes(b"different checkpoint")
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "promotion": {"payload_sha256": payload_sha256(destination / "payload")}
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="existing baseline payload does not match expected source SHA-256"
    ):
        promote_to_baseline(
            source,
            destination,
            _baseline_manifest(),
            validate=lambda _: BaselineValidation("validate", ("check",)),
            expected_source_sha256=expected,
        )


def test_failed_validation_leaves_no_baseline_artifact(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "baseline" / "candidate-v1"

    def reject(_: Path) -> BaselineValidation:
        raise ValueError("validation failed")

    with pytest.raises(ValueError, match="validation failed"):
        promote_to_baseline(source, destination, _baseline_manifest(), validate=reject)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_promotion_rejects_validator_that_changes_staged_payload(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text('{"net_return": 0.12}\n', encoding="utf-8")
    destination = tmp_path / "baseline" / "candidate-v1"

    def mutate(path: Path) -> BaselineValidation:
        path.write_text('{"net_return": 0.99}\n', encoding="utf-8")
        return BaselineValidation("validate-candidate", ("net_return",))

    with pytest.raises(ValueError, match="modified the staged payload"):
        promote_to_baseline(source, destination, _baseline_manifest(), validate=mutate)

    assert not destination.exists()
    assert source.read_text(encoding="utf-8") == '{"net_return": 0.12}\n'


def test_existing_destination_is_never_overwritten_or_validated(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "baseline"
    destination.mkdir()
    sentinel = destination / "curated.txt"
    sentinel.write_text("keep\n", encoding="utf-8")
    validator_called = False

    def validate(_: Path) -> BaselineValidation:
        nonlocal validator_called
        validator_called = True
        return BaselineValidation("validate-candidate", ("manifest",))

    with pytest.raises(FileExistsError):
        promote_to_baseline(source, destination, _baseline_manifest(), validate=validate)

    assert not validator_called
    assert sentinel.read_text(encoding="utf-8") == "keep\n"


def test_promotion_requires_baseline_promotable_retention(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}\n", encoding="utf-8")
    manifest = ArtifactManifest(kind="evaluation", artifact_id="evaluation:abc123")

    with pytest.raises(ValueError, match="not baseline-promotable"):
        promote_to_baseline(
            source,
            tmp_path / "baseline",
            manifest,
            validate=lambda _: BaselineValidation("validate", ("manifest",)),
        )


@pytest.mark.parametrize(
    "manifest, message",
    [
        (
            ArtifactManifest(
                kind="evaluation",
                artifact_id="evaluation:abc123",
                retention=RetentionClass.BASELINE_PROMOTABLE,
                provenance={"source_revision": "abc123"},
            ),
            "requires a parent artifact identity",
        ),
        (
            ArtifactManifest(
                kind="evaluation",
                artifact_id="evaluation:abc123",
                retention=RetentionClass.BASELINE_PROMOTABLE,
                parents=("run:seed42",),
            ),
            "requires provenance.source_revision",
        ),
    ],
)
def test_promotion_requires_source_lineage(
    tmp_path: Path, manifest: ArtifactManifest, message: str
) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        promote_to_baseline(
            source,
            tmp_path / "baseline",
            manifest,
            validate=lambda _: BaselineValidation("validate", ("manifest",)),
        )


def test_payload_identity_includes_symlink_target_and_rejects_special_entries(
    tmp_path: Path,
) -> None:
    source = tmp_path / "tree"
    source.mkdir()
    nested = source / "nested"
    nested.mkdir()
    (nested / "payload.txt").write_text("nested content", encoding="utf-8")
    target = source / "payload.txt"
    target.write_text("content", encoding="utf-8")
    link = source / "payload-link"
    link.symlink_to(target.name)

    digest_with_link = payload_sha256(source)
    link.unlink()
    link.symlink_to("different-target")
    digest_with_other_link = payload_sha256(source)

    assert digest_with_link != digest_with_other_link
    fifo = source / "unsupported.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="unsupported baseline payload entry"):
        payload_sha256(source)


def test_promotion_rejects_special_source_and_invalid_validator_result(tmp_path: Path) -> None:
    fifo = tmp_path / "candidate.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file or directory"):
        promote_to_baseline(
            fifo,
            tmp_path / "baseline-special-source",
            _baseline_manifest(),
            validate=lambda _: BaselineValidation("validate", ("manifest",)),
        )
    with pytest.raises(ValueError, match="regular file or directory"):
        payload_sha256(fifo)

    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="missing.json"):
        promote_to_baseline(
            missing,
            tmp_path / "baseline-missing-source",
            _baseline_manifest(),
            validate=lambda _: BaselineValidation("validate", ("manifest",)),
        )

    source = tmp_path / "candidate.json"
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError, match="must return BaselineValidation"):
        promote_to_baseline(
            source,
            tmp_path / "baseline-invalid-validation",
            _baseline_manifest(),
            validate=cast(Any, lambda _: "accepted"),
        )


@pytest.mark.parametrize(
    "command,checks",
    [("", ("manifest",)), ("validate", ()), ("validate", ("",))],
)
def test_validation_evidence_requires_command_and_passed_checks(
    command: str, checks: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="baseline validation evidence"):
        BaselineValidation(command, checks)


def test_promotion_rejects_malformed_expected_source_sha256(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="expected_source_sha256 must be a lowercase SHA-256"):
        promote_to_baseline(
            source,
            tmp_path / "baseline-bad-sha",
            _baseline_manifest(),
            validate=lambda _: BaselineValidation("validate", ("manifest",)),
            expected_source_sha256="NOT-A-VALID-SHA256",
        )
