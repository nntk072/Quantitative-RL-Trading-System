"""Typed attempt and checkpoint manifests: validated on read, canonical on write.

An attempt manifest names one run attempt and the artifacts it produced. A checkpoint manifest
names one checkpoint file, its kind and its step. Both are JSON. Reading refuses unknown fields,
missing fields, wrong types and unknown enumerations, so a corrupt or foreign file never loads as
evidence. Writing is canonical (sorted keys, fixed separators), so the same content always has the
same SHA-256.

Tensor checkpoints use ``artifacts.safetensors_format`` (F32 safetensors serialization)
without pickle or torch.load fallback.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Final

ATTEMPT_SCHEMA: Final[str] = "qrl.attempt_manifest.v1"
CHECKPOINT_SCHEMA: Final[str] = "qrl.checkpoint_manifest.v1"
RUN_SCHEMA: Final[str] = "qrl.run_manifest.v1"
RUN_MANIFEST_VERSION: Final[int] = 7
ENGINEERING_STATUSES: Final[frozenset[str]] = frozenset(
    {"succeeded", "failed", "interrupted", "blocked"}
)
SCIENTIFIC_OUTCOMES: Final[frozenset[str]] = frozenset({"not_evaluated", "evaluated"})
CHECKPOINT_KINDS: Final[frozenset[str]] = frozenset({"full_resume", "inference_only"})
_HEX = frozenset("0123456789abcdef")


class ManifestError(ValueError):
    """Raised when a manifest is malformed, inconsistent or does not match its digest."""


def _sha256_hex(value: object, label: str) -> str:
    """Check that a value is a lowercase SHA-256 hex digest.

    Args:
        value: Value to check.
        label: Field name for the error message.

    Returns:
        The digest.

    Raises:
        ManifestError: If the value is not a 64-character lowercase hex string.
    """
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX:
        raise ManifestError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _text(value: object, label: str) -> str:
    """Check that a value is a non-empty string.

    Args:
        value: Value to check.
        label: Field name for the error message.

    Returns:
        The string.

    Raises:
        ManifestError: If the value is not a non-empty string.
    """
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{label} must be a non-empty string")
    return value


def _count(value: object, label: str) -> int:
    """Check that a value is a non-negative integer, not a boolean.

    Args:
        value: Value to check.
        label: Field name for the error message.

    Returns:
        The integer.

    Raises:
        ManifestError: If the value is not a non-negative integer.
    """
    if type(value) is not int or value < 0:
        raise ManifestError(f"{label} must be a non-negative integer")
    return value


def _one_of(value: object, allowed: frozenset[str], label: str) -> str:
    """Check that a value is one of an enumerated set.

    Args:
        value: Value to check.
        allowed: Allowed values.
        label: Field name for the error message.

    Returns:
        The value.

    Raises:
        ManifestError: If the value is not allowed.
    """
    if not isinstance(value, str) or value not in allowed:
        raise ManifestError(f"{label} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _canonical(payload: dict[str, Any]) -> bytes:
    """Serialize a payload canonically.

    Args:
        payload: JSON-compatible mapping.

    Returns:
        UTF-8 bytes with sorted keys and no insignificant whitespace.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _read(data: bytes, schema: str, names: frozenset[str], label: str) -> dict[str, Any]:
    """Parse JSON bytes and check the schema name and the exact field set.

    Args:
        data: Raw manifest bytes.
        schema: Schema name the document must declare.
        names: Exact set of field names.
        label: Manifest kind for error messages.

    Returns:
        The parsed mapping.

    Raises:
        ManifestError: If the bytes are not JSON, the schema differs, or fields are missing or extra.
    """
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{label} must be a JSON object")
    if payload.get("schema") != schema:
        raise ManifestError(f"{label} schema must be {schema!r}")
    keys = set(payload) - {"schema"}
    missing = names - keys
    extra = keys - names
    if missing:
        raise ManifestError(f"{label} is missing fields {sorted(missing)}")
    if extra:
        raise ManifestError(f"{label} has unknown fields {sorted(extra)}")
    return {key: value for key, value in payload.items() if key != "schema"}


@dataclass(frozen=True)
class AttemptManifest:
    """One run attempt: its identity, outcome and the digests of what it produced.

    Attributes:
        attempt_id: Registry attempt identifier.
        run_id: Run the attempt belongs to.
        resume_id: Resume identity of the run.
        attempt_number: One-based attempt number.
        engineering_status: Terminal engineering state.
        scientific_outcome: ``not_evaluated`` or ``evaluated``.
        config_sha256: Digest of the frozen configuration.
        code_identity: Source identity recorded by the registry.
    """

    SCHEMA: ClassVar[str] = ATTEMPT_SCHEMA

    attempt_id: str
    run_id: str
    resume_id: str
    attempt_number: int
    engineering_status: str
    scientific_outcome: str
    config_sha256: str
    code_identity: str

    def __post_init__(self) -> None:
        """Validate every field once at construction."""
        _text(self.attempt_id, "attempt_id")
        _text(self.run_id, "run_id")
        _text(self.resume_id, "resume_id")
        _count(self.attempt_number, "attempt_number")
        if self.attempt_number < 1:
            raise ManifestError("attempt_number is one-based")
        _one_of(self.engineering_status, ENGINEERING_STATUSES, "engineering_status")
        _one_of(self.scientific_outcome, SCIENTIFIC_OUTCOMES, "scientific_outcome")
        _sha256_hex(self.config_sha256, "config_sha256")
        _text(self.code_identity, "code_identity")

    def to_bytes(self) -> bytes:
        """Return the canonical JSON bytes of the manifest.

        Returns:
            Canonical UTF-8 JSON.
        """
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        return _canonical({"schema": self.SCHEMA} | payload)

    def sha256(self) -> str:
        """Return the digest of the canonical bytes.

        Returns:
            Lowercase SHA-256 hex digest.
        """
        return hashlib.sha256(self.to_bytes()).hexdigest()

    @classmethod
    def from_bytes(cls, data: bytes) -> AttemptManifest:
        """Parse and validate an attempt manifest.

        Args:
            data: Raw manifest bytes.

        Returns:
            The validated manifest.

        Raises:
            ManifestError: If the document is malformed or inconsistent.
        """
        names = frozenset(f.name for f in fields(cls))
        payload = _read(data, ATTEMPT_SCHEMA, names, "attempt manifest")
        manifest = cls(**payload)
        if manifest.to_bytes() != data:
            raise ManifestError("attempt manifest is not in canonical form")
        return manifest


@dataclass(frozen=True)
class CheckpointManifest:
    """One checkpoint file: its kind, digest and step.

    Attributes:
        kind: ``full_resume`` or ``inference_only``.
        sha256: Digest of the checkpoint file's bytes.
        step: Completed training steps when the checkpoint was written.
        attempt_id: Attempt that wrote the checkpoint.
    """

    SCHEMA: ClassVar[str] = CHECKPOINT_SCHEMA

    kind: str
    sha256: str
    step: int
    attempt_id: str

    def __post_init__(self) -> None:
        """Validate every field once at construction."""
        _one_of(self.kind, CHECKPOINT_KINDS, "kind")
        _sha256_hex(self.sha256, "sha256")
        _count(self.step, "step")
        _text(self.attempt_id, "attempt_id")

    def to_bytes(self) -> bytes:
        """Return the canonical JSON bytes of the manifest.

        Returns:
            Canonical UTF-8 JSON.
        """
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        return _canonical({"schema": self.SCHEMA} | payload)

    def sha256_of_manifest(self) -> str:
        """Return the digest of the canonical manifest bytes.

        Returns:
            Lowercase SHA-256 hex digest of the manifest.
        """
        return hashlib.sha256(self.to_bytes()).hexdigest()

    @classmethod
    def from_bytes(cls, data: bytes) -> CheckpointManifest:
        """Parse and validate a checkpoint manifest.

        Args:
            data: Raw manifest bytes.

        Returns:
            The validated manifest.

        Raises:
            ManifestError: If the document is malformed or inconsistent.
        """
        names = frozenset(f.name for f in fields(cls))
        payload = _read(data, CHECKPOINT_SCHEMA, names, "checkpoint manifest")
        manifest = cls(**payload)
        if manifest.to_bytes() != data:
            raise ManifestError("checkpoint manifest is not in canonical form")
        return manifest


@dataclass(frozen=True)
class RunManifest:
    """The fields of a run manifest that identify its checkpoint and step count.

    This is the typed record of the v7 run manifest's identity fields. The full JSON document is
    still written by ``evaluation.reporting.run_manifest``; this record validates the fields the
    result registry depends on, so a checkpoint's kind and hash cannot be misread.

    Attributes:
        manifest_version: Must equal ``RUN_MANIFEST_VERSION``.
        seed: Run seed, a non-negative integer.
        completed_steps: Completed training steps.
        checkpoint_path: Checkpoint path as the run document records it, or None with no checkpoint.
        checkpoint_sha256: Digest of the checkpoint file, or None with no checkpoint.
        checkpoint_kind: ``full_resume`` or ``inference_only``, or None with no checkpoint.
    """

    SCHEMA: ClassVar[str] = RUN_SCHEMA

    manifest_version: int
    seed: int
    completed_steps: int
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    checkpoint_kind: str | None

    def __post_init__(self) -> None:
        """Validate every field, and require the checkpoint fields to be present together."""
        if type(self.manifest_version) is not int or self.manifest_version != RUN_MANIFEST_VERSION:
            raise ManifestError(f"manifest_version must be {RUN_MANIFEST_VERSION}")
        if type(self.seed) is not int or self.seed < 0:
            raise ManifestError("seed must be a non-negative integer")
        _count(self.completed_steps, "completed_steps")
        present = (self.checkpoint_path, self.checkpoint_sha256, self.checkpoint_kind)
        if any(value is None for value in present) and not all(value is None for value in present):
            raise ManifestError("checkpoint path, sha256 and kind must all be set or all be absent")
        if self.checkpoint_path is not None:
            _text(self.checkpoint_path, "checkpoint_path")
            _sha256_hex(self.checkpoint_sha256, "checkpoint_sha256")
            _one_of(self.checkpoint_kind, CHECKPOINT_KINDS, "checkpoint_kind")

    def to_bytes(self) -> bytes:
        """Return the canonical JSON bytes of the record.

        Returns:
            Canonical UTF-8 JSON.
        """
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        return _canonical({"schema": self.SCHEMA} | payload)

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> RunManifest:
        """Validate the identity fields of a full v7 run manifest document.

        Args:
            document: The run manifest document as the writer builds it, before serialization.

        Returns:
            The validated identity record.

        Raises:
            ManifestError: If the document has no checkpoint block or its identity fields are
                missing, inconsistent or out of range.
        """
        checkpoint = document.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise ManifestError("run document has no checkpoint block")
        return cls(
            manifest_version=document.get("manifest_version"),  # type: ignore[arg-type]
            seed=document.get("seed"),  # type: ignore[arg-type]
            completed_steps=document.get("completed_steps"),  # type: ignore[arg-type]
            checkpoint_path=checkpoint.get("path"),
            checkpoint_sha256=checkpoint.get("sha256"),
            checkpoint_kind=checkpoint.get("kind"),
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> RunManifest:
        """Parse and validate a run manifest record.

        Args:
            data: Raw record bytes.

        Returns:
            The validated record.

        Raises:
            ManifestError: If the document is malformed, inconsistent or not canonical.
        """
        names = frozenset(f.name for f in fields(cls))
        payload = _read(data, RUN_SCHEMA, names, "run manifest")
        manifest = cls(**payload)
        if manifest.to_bytes() != data:
            raise ManifestError("run manifest is not in canonical form")
        return manifest


# Top-level keys of the v7 run document and the type each must have. The four schema blocks may be
# null when a configuration leaves them unset.
RUN_DOCUMENT_FIELDS: Final[dict[str, type | tuple[type, ...]]] = {
    "manifest_version": int,
    "repository": str,
    "source": dict,
    "config": dict,
    "datasets": dict,
    "split": dict,
    "seed": int,
    "completed_steps": int,
    "action_schema": (dict, type(None)),
    "observation_schema": (dict, type(None)),
    "sequence_feature_schema": (dict, type(None)),
    "stop_candidate_schema": (dict, type(None)),
    "training_architecture": dict,
    "training_protocol": dict,
    "feature_fit_scope": str,
    "feature_cache": dict,
    "feature_normalization": dict,
    "checkpoint": dict,
    "execution_protocol": dict,
    "metrics_protocol": dict,
    "runtime": dict,
    "artifact_paths": dict,
}


def validate_run_document(document: Mapping[str, Any]) -> None:
    """Validate v7 fields and the optional learning result emitted by the seed runner.

    Args:
        document: The run manifest document before serialization.

    Raises:
        ManifestError: If a field is missing, unknown, or has the wrong type, or if the
            manifest version or feature-fit scope is not the one this module reads.
    """
    missing = sorted(set(RUN_DOCUMENT_FIELDS) - set(document))
    unknown = sorted(set(document) - set(RUN_DOCUMENT_FIELDS) - {"learning_result"})
    if "learning_result" in document and not isinstance(document["learning_result"], dict):
        raise ManifestError("run document field learning_result has the wrong type")
    if missing or unknown:
        raise ManifestError(f"run document fields: missing {missing}, unknown {unknown}")
    for name, expected in RUN_DOCUMENT_FIELDS.items():
        value = document[name]
        # An exact type check for integers: bool is an int subclass and is refused.
        ok = type(value) is int if expected is int else isinstance(value, expected)
        if not ok:
            raise ManifestError(f"run document field {name} has the wrong type")
    if document["manifest_version"] != RUN_MANIFEST_VERSION:
        raise ManifestError(f"run document manifest_version must be {RUN_MANIFEST_VERSION}")
    if document["feature_fit_scope"] != "train_mask_only":
        raise ManifestError("run document feature_fit_scope must be train_mask_only")


def verify_checkpoint_file(manifest: CheckpointManifest, checkpoint: bytes) -> None:
    """Check that checkpoint bytes are the ones the manifest names.

    Args:
        manifest: Validated checkpoint manifest.
        checkpoint: Bytes of the checkpoint file.

    Raises:
        ManifestError: If the digest differs.
    """
    if hashlib.sha256(checkpoint).hexdigest() != manifest.sha256:
        raise ManifestError("checkpoint bytes do not match the manifest sha256")


__all__ = [
    "AttemptManifest",
    "CheckpointManifest",
    "ManifestError",
    "RunManifest",
    "verify_checkpoint_file",
]
