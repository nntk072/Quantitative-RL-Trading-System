from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ArtifactId:
    """Stable content identity for one artifact and its semantic inputs.

    Attributes:
        kind: Artifact category used to namespace the digest.
        digest: SHA-256 hex digest of canonical semantic inputs.
    """

    kind: str
    digest: str

    def __str__(self) -> str:
        """Return the identity as ``kind:digest``.

        Returns:
            Kind and digest joined by a colon.
        """
        return f"{self.kind}:{self.digest}"


def artifact_id(kind: str, semantic_inputs: Any) -> ArtifactId:
    """Create a deterministic artifact identity from its kind and semantic inputs.

    Args:
        kind: Namespace identifying the artifact type.
        semantic_inputs: JSON-compatible values that determine artifact contents.

    Returns:
        Identity containing the kind and canonical SHA-256 digest.
    """
    payload = json.dumps(
        semantic_inputs, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return ArtifactId(kind, hashlib.sha256(payload).hexdigest())


def canonical_json_line(payload: Any) -> bytes:
    """Serialize one value as the canonical JSON line used by logical digests.

    Keys are sorted, separators carry no whitespace, non-finite floats are written
    as their JSON extensions, and the line ends with a newline. Digests that feed
    these lines in a fixed order are therefore independent of Python dict ordering.

    Args:
        payload: JSON-compatible value, such as a mapping, sequence, or scalar.

    Returns:
        UTF-8 bytes of the canonical line, including the trailing newline.
    """
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=True) + "\n"
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    """Hash file contents in bounded memory for artifact provenance.

    Args:
        path: File to hash, read in 8 MiB chunks.

    Returns:
        Lowercase SHA-256 hex digest of the file contents.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
