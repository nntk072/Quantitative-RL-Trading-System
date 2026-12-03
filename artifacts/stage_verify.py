"""Stage-local-then-verify (ARTIFACT-STORE item 6): copy outputs to node-local storage, verify, publish.

A job writes its outputs to node-local scratch first. Before the allocation ends, each staged file is
checked against the digest its manifest recorded. Only verified files are copied to the shared
directory, through a temporary file and an atomic rename, so a reader never sees a partial or
unverified artifact. A digest mismatch stops the publication and removes the staged copy.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path


class StagingError(RuntimeError):
    """A staged output failed verification; nothing unverified was published."""


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks.

    Args:
        path: File whose bytes are hashed.

    Returns:
        Lowercase hex SHA-256 digest of the file.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_then_publish(
    outputs: Mapping[str, Path],
    manifest_sha256: Mapping[str, str],
    stage_dir: Path,
    publish_dir: Path,
) -> dict[str, Path]:
    """Copy each output to ``stage_dir``, verify it, and publish it to ``publish_dir`` atomically.

    Args:
        outputs: Logical name to the file the job wrote.
        manifest_sha256: Logical name to the SHA-256 the manifest recorded; every output needs one.
        stage_dir: Node-local directory for the staged copies.
        publish_dir: Shared directory that receives verified files.

    Returns:
        Logical name to the published path.

    Raises:
        StagingError: If an output lacks a recorded digest, is missing, or its digest differs. Staged
            copies that failed are removed; nothing is published when any output fails.
    """
    missing_digest = sorted(set(outputs) - set(manifest_sha256))
    if missing_digest:
        raise StagingError(f"outputs without a manifest digest: {missing_digest}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    publish_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    try:
        for name, source in sorted(outputs.items()):
            if not source.is_file():
                raise StagingError(f"output {name} is missing: {source}")
            target = stage_dir / name
            shutil.copy2(source, target)
            staged[name] = target
            actual = _sha256(target)
            if actual != manifest_sha256[name]:
                raise StagingError(f"output {name} digest {actual} differs from the manifest")
    except StagingError:
        for path in staged.values():
            path.unlink(missing_ok=True)
        raise
    published: dict[str, Path] = {}
    for name, path in sorted(staged.items()):
        destination = publish_dir / name
        handle, temp_name = tempfile.mkstemp(dir=publish_dir, prefix=f".{name}.", suffix=".part")
        os.close(handle)
        try:
            shutil.copyfile(path, temp_name)
            os.replace(temp_name, destination)
        finally:
            Path(temp_name).unlink(missing_ok=True)
        published[name] = destination
    return published
