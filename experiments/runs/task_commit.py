"""Per-attempt publication and verification of task results.

Workers write only inside their own attempt directory. A result is published in
this order: output files, then ``manifest.json`` (atomically), then the
``_COMPLETE.json`` marker (atomically, last). The controller accepts an attempt only
when the marker, the manifest digest and every listed output digest all verify.
Anything less (no marker, a marker whose digest disagrees, a truncated output) is
an incomplete attempt. Incomplete attempt directories are kept as evidence, never
deleted or silently reused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from artifacts.atomic import write_json_atomic, write_text_atomic
from artifacts.identity import file_sha256
from experiments.runs.task_graph import DagError
from experiments.runs.task_state import ScientificOutcome

COMPLETE_MARKER = "_COMPLETE.json"
FAILED_MARKER = "_FAILED.json"
MANIFEST = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1


class AttemptVerdict(StrEnum):
    """What the controller may conclude from an attempt directory."""

    COMMITTED = "committed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"


class CommitConflictError(DagError):
    """A worker tried to publish a result that contradicts one already committed."""


@dataclass(frozen=True, slots=True)
class AttemptCommit:
    """Verified view of one attempt directory.

    Attributes:
        verdict: Committed, failed (explicit non-retryable failure), or incomplete.
        reason: Explanation for the verdict.
        manifest_sha256: Digest of the manifest when committed.
        outcome: Scientific outcome declared by the committed manifest.
        outputs: Logical output names published by the committed manifest.
    """

    verdict: AttemptVerdict
    reason: str
    manifest_sha256: str | None = None
    outcome: ScientificOutcome = ScientificOutcome.NOT_APPLICABLE
    outputs: tuple[str, ...] = ()
    result_sha256: str | None = None


def _resolve_inside(attempt_dir: Path, relpath: str) -> Path | None:
    """Resolve a relative output path that must stay inside the attempt directory.

    Args:
        attempt_dir: Attempt directory that owns the output.
        relpath: Relative path recorded in the manifest.

    Returns:
        Resolved path, or None when the path is absolute, escapes the directory,
        or passes through a symbolic link.
    """
    relative = Path(relpath)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        return None
    candidate = attempt_dir / relative
    if candidate.is_symlink():
        return None
    root = attempt_dir.resolve()
    if not candidate.resolve().is_relative_to(root):
        return None
    return candidate


def _result_digest(task_key: str, outcome: str, entries: Sequence[Mapping[str, Any]]) -> str:
    """Digest the scientific result, independent of which attempt produced it.

    Two attempts that produce identical outputs and outcome share this digest, so a
    late duplicate is recognized as the same result rather than a conflict.

    Args:
        task_key: Idempotency key of the task node.
        outcome: Scientific outcome value.
        entries: Output entries with name, sha256 and bytes.

    Returns:
        Hex digest of the canonical result payload.
    """
    payload = {
        "task_key": task_key,
        "scientific_outcome": outcome,
        "outputs": [
            {"name": entry["name"], "sha256": entry["sha256"], "bytes": entry["bytes"]}
            for entry in entries
        ],
    }
    return _digest(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _read_object(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, returning None when it is missing, unreadable or not an object.

    Args:
        path: File to read.

    Returns:
        Parsed mapping, or None.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _digest(payload: bytes) -> str:
    """Compute a SHA-256 hex digest of bytes.

    Args:
        payload: Bytes to hash.

    Returns:
        Hex digest.
    """
    return hashlib.sha256(payload).hexdigest()


def verify_attempt(attempt_dir: Path, *, task_key: str, attempt_id: str) -> AttemptCommit:
    """Decide what an attempt directory proves, checking every digest it claims.

    Args:
        attempt_dir: Directory of one attempt.
        task_key: Idempotency key the attempt must belong to.
        attempt_id: Attempt identifier the attempt must carry.

    Returns:
        Verified verdict with the manifest digest and outputs when committed.
    """
    complete = attempt_dir / COMPLETE_MARKER
    failed = attempt_dir / FAILED_MARKER
    if complete.exists() and failed.exists():
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "both completion and failure markers exist")
    if failed.exists():
        marker = _read_object(failed)
        if marker is None:
            return AttemptCommit(AttemptVerdict.INCOMPLETE, "unreadable failure marker")
        return AttemptCommit(AttemptVerdict.FAILED, str(marker.get("reason", "failed")))
    if not complete.exists():
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "no completion marker")
    marker = _read_object(complete)
    if marker is None:
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "unreadable completion marker")
    if marker.get("task_key") != task_key or marker.get("attempt_id") != attempt_id:
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "marker belongs to another task or attempt")
    manifest_path = attempt_dir / MANIFEST
    if not manifest_path.is_file():
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "manifest is missing")
    raw = manifest_path.read_bytes()
    manifest_sha = _digest(raw)
    if manifest_sha != marker.get("manifest_sha256"):
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "manifest checksum does not match marker")
    manifest = _read_object(manifest_path)
    if (
        manifest is None
        or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("task_key") != task_key
        or manifest.get("attempt_id") != attempt_id
    ):
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "manifest does not match this attempt")
    try:
        outcome = ScientificOutcome(str(manifest.get("scientific_outcome")))
    except ValueError:
        return AttemptCommit(
            AttemptVerdict.INCOMPLETE, "manifest has an unknown scientific outcome"
        )
    entries = manifest.get("outputs")
    if not isinstance(entries, list):
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "manifest outputs are malformed")
    verified: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            return AttemptCommit(AttemptVerdict.INCOMPLETE, "manifest output entry is malformed")
        path = _resolve_inside(attempt_dir, str(entry.get("path", "")))
        if path is None or not path.is_file():
            return AttemptCommit(
                AttemptVerdict.INCOMPLETE, f"output {entry.get('name')} is missing"
            )
        if path.stat().st_size != entry.get("bytes") or file_sha256(path) != entry.get("sha256"):
            return AttemptCommit(
                AttemptVerdict.INCOMPLETE, f"output {entry.get('name')} checksum mismatch"
            )
        verified.append(entry)
    result_sha = _result_digest(task_key, outcome.value, verified)
    if result_sha != marker.get("result_sha256"):
        return AttemptCommit(AttemptVerdict.INCOMPLETE, "result digest does not match marker")
    return AttemptCommit(
        AttemptVerdict.COMMITTED,
        "committed",
        manifest_sha,
        outcome,
        tuple(str(entry["name"]) for entry in verified),
        result_sha,
    )


def publish_attempt(
    attempt_dir: Path,
    *,
    task_key: str,
    attempt_id: str,
    outputs: Mapping[str, str],
    outcome: ScientificOutcome,
) -> AttemptCommit:
    """Commit a finished attempt. Re-publishing identical results is a no-op.

    Args:
        attempt_dir: Directory of this attempt; output files must already exist inside it.
        task_key: Idempotency key of the task node.
        attempt_id: Attempt identifier.
        outputs: Logical output name mapped to a path relative to ``attempt_dir``.
        outcome: Scientific outcome of this result.

    Returns:
        Verified committed view of the attempt.

    Raises:
        CommitConflictError: If a different result is already committed or failed here.
        DagError: If an output is missing or escapes the attempt directory.
    """
    if (attempt_dir / FAILED_MARKER).exists():
        raise CommitConflictError("a failure is already published for this attempt")
    references: list[dict[str, Any]] = []
    for name, relpath in sorted(outputs.items()):
        if not name.strip():
            raise DagError("output names must be non-empty")
        path = _resolve_inside(attempt_dir, relpath)
        if path is None or not path.is_file():
            raise DagError(f"output {name} is missing or outside the attempt directory")
        references.append(
            {
                "name": name,
                "path": relpath,
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "task_key": task_key,
        "attempt_id": attempt_id,
        "scientific_outcome": outcome.value,
        "outputs": references,
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    digest = _digest(text.encode("utf-8"))
    result_sha = _result_digest(task_key, outcome.value, references)
    if (attempt_dir / COMPLETE_MARKER).exists():
        existing = verify_attempt(attempt_dir, task_key=task_key, attempt_id=attempt_id)
        if existing.verdict is AttemptVerdict.COMMITTED and existing.manifest_sha256 == digest:
            return existing
        raise CommitConflictError("a different result is already committed for this attempt")
    write_text_atomic(attempt_dir / MANIFEST, text)
    write_json_atomic(
        attempt_dir / COMPLETE_MARKER,
        {
            "attempt_id": attempt_id,
            "manifest_sha256": digest,
            "result_sha256": result_sha,
            "task_key": task_key,
        },
        default=None,
    )
    return verify_attempt(attempt_dir, task_key=task_key, attempt_id=attempt_id)


def publish_failure(
    attempt_dir: Path, *, task_key: str, attempt_id: str, reason: str
) -> AttemptCommit:
    """Record a non-retryable engineering failure, such as rejected input data.

    Args:
        attempt_dir: Directory of this attempt.
        task_key: Idempotency key of the task node.
        attempt_id: Attempt identifier.
        reason: Explanation kept for the run record.

    Returns:
        Verified view of the attempt, which is a failed verdict.

    Raises:
        CommitConflictError: If the attempt already committed a result.
    """
    if (attempt_dir / COMPLETE_MARKER).exists():
        raise CommitConflictError("the attempt already committed a result")
    write_json_atomic(
        attempt_dir / FAILED_MARKER,
        {"attempt_id": attempt_id, "reason": reason, "task_key": task_key},
        default=None,
    )
    return verify_attempt(attempt_dir, task_key=task_key, attempt_id=attempt_id)
