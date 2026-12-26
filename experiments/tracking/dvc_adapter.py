"""Attest an immutable dataset manifest through an optional read-only DVC seam."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .errors import TrackingError


@dataclass(frozen=True, slots=True)
class DvcVersion:
    """Provider remote name and full immutable Git revision for the manifest."""

    remote: str
    revision: str


class DvcManifestClient(Protocol):
    """Read the canonical manifest digest at a pinned DVC version."""

    def manifest_sha256(self, version: DvcVersion, dataset_id: str) -> str:
        """Read and hash only the manifest for the repository dataset ID.

        Args:
            version: Approved remote name and full Git revision.
            dataset_id: SHA-256 naming the local dataset manifest.

        Returns:
            SHA-256 of the remotely tracked manifest bytes at that revision.
        """
        ...


def verify_dataset_version(
    client: DvcManifestClient,
    dataset_root: Path,
    version: DvcVersion,
    *,
    approved_remotes: frozenset[str],
) -> str:
    """Require the local dataset identity to match a pinned remote manifest.

    Args:
        client: Optional read-only binding without an upload operation.
        dataset_root: Repository-published dataset directory named by its manifest hash.
        version: Approved named remote and full 40- or 64-digit Git revision.
        approved_remotes: Remote names from the caller's data authorization policy.

    Returns:
        The shared manifest SHA-256.

    Raises:
        TrackingError: If authorization, either identity, or tracking fails.
        OSError: If the local manifest cannot be read.
    """
    from artifacts.identity import file_sha256
    from market_data.partitioned_bars import MANIFEST_NAME

    if version.remote not in approved_remotes or not re.fullmatch(r"[\w.-]+", version.remote):
        raise TrackingError("DVC remote is not approved")
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", version.revision):
        raise TrackingError("DVC requires an immutable Git revision")
    digest = file_sha256(dataset_root / MANIFEST_NAME)
    if digest != dataset_root.name:
        raise TrackingError("DVC local manifest identity mismatch")
    try:
        remote_digest = client.manifest_sha256(version, digest)
    except Exception:
        raise TrackingError("DVC manifest lookup failed") from None
    if remote_digest != digest:
        raise TrackingError("DVC remote manifest identity mismatch")
    return digest
