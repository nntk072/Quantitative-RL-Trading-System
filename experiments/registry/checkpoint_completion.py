"""Checkpoint producer: publish one finalized checkpoint of an attempt to the result registry.

The producer reads only what the run manifest declares: the checkpoint's SHA-256, its step count
and its kind. It refuses a checkpoint whose bytes do not match the declared hash, and a manifest
that declares no kind, because the registry must record the kind exactly as declared.

The current run manifest declares no kind, so this producer refuses every manifest that lacks one.
The kind field is an owner decision (see planning/native_modernization/generate_reports.py and the
goal decisions log); until it is decided, real checkpoints are not published.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from artifacts.blobs import BlobStore
from training.configuration.variant_registry import RunIdentity, attempt_key

from .publish import _artifact_row, publish_rows
from .records import Publication, RegistryIntegrityError, RegistryLayout
from .schema import CHECKPOINT_KINDS

CHECKPOINT_PRODUCER = "experiments.learning.checkpoint"
CHECKPOINT_MEDIA_TYPE = "application/octet-stream"


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, read in chunks.

    Args:
        path: File to hash.

    Returns:
        The lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def declared_checkpoint(manifest: Mapping[str, Any]) -> tuple[str, str, int]:
    """Read the kind, hash and step the run manifest declares for its checkpoint.

    Args:
        manifest: Run manifest as loaded from its JSON file.

    Returns:
        The declared kind, the declared SHA-256 and the completed step count.

    Raises:
        ValueError: If the manifest declares no checkpoint kind, hash or step, or an unknown kind.
    """
    block = manifest.get("checkpoint")
    if not isinstance(block, Mapping):
        raise ValueError("run manifest has no checkpoint block")
    kind = block.get("kind")
    if kind is None:
        raise ValueError("run manifest does not declare a checkpoint kind; refusing to publish")
    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"run manifest declares unknown checkpoint kind {kind!r}")
    sha256 = block.get("sha256")
    if not isinstance(sha256, str) or not sha256:
        raise ValueError("run manifest does not declare a checkpoint sha256")
    steps = manifest.get("completed_steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("run manifest does not declare a valid completed_steps")
    return str(kind), sha256, steps


def record_checkpoint(
    root: Path,
    *,
    identity: RunIdentity,
    attempt_number: int,
    manifest: Mapping[str, Any],
    checkpoint_path: Path,
) -> Publication:
    """Publish one finalized checkpoint, linked to its attempt, into the registry at ``root``.

    The attempt itself must already be published by the run-completion producer; the registry
    checks that link when it rebuilds the read model.

    Args:
        root: Registry root directory.
        identity: Registry identity of the run.
        attempt_number: One-based attempt number that wrote the checkpoint.
        manifest: Run manifest that declares the checkpoint.
        checkpoint_path: Finalized checkpoint file.

    Returns:
        The publication that was stored.

    Raises:
        ValueError: If the manifest does not declare the checkpoint, or the file is missing.
        RegistryIntegrityError: If the file's SHA-256 differs from the declared one.
    """
    kind, declared_sha, steps = declared_checkpoint(manifest)
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint file is missing: {checkpoint_path}")
    actual_sha = _sha256_file(checkpoint_path)
    if actual_sha != declared_sha:
        raise RegistryIntegrityError(
            f"checkpoint SHA-256 {actual_sha} does not match the manifest's {declared_sha}"
        )
    layout = RegistryLayout(root)
    blobs = BlobStore(layout.blobs)
    ref = blobs.put_file(checkpoint_path, media_type=CHECKPOINT_MEDIA_TYPE)
    attempt = attempt_key(identity, attempt_number)
    rows = {
        "artifact_refs": [_artifact_row(blobs, ref.sha256, CHECKPOINT_MEDIA_TYPE)],
        "checkpoints": [
            {
                "checkpoint_id": f"{attempt}/{ref.sha256}",
                "attempt_id": attempt,
                "artifact_sha256": ref.sha256,
                "kind": kind,
                "step": steps,
            }
        ],
    }
    return publish_rows(layout, CHECKPOINT_PRODUCER, rows)


__all__ = ["CHECKPOINT_PRODUCER", "declared_checkpoint", "record_checkpoint"]
