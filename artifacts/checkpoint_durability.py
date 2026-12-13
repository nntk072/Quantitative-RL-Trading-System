"""Durable checkpoint validation: a finalized checkpoint must be a complete, verified file.

A checkpoint is accepted only when its bytes match the digest the manifest declares and, for a zip
container (the Stable-Baselines3 format), every member decompresses with a matching CRC. A
truncated or partly written file therefore fails here, not on a later resume.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from .identity import file_sha256
from .integrity import ArtifactChecksumError, ArtifactFileMissingError


def validate_durable_checkpoint(path: str | Path, *, expected_sha256: str) -> None:
    """Refuse a checkpoint file that is missing, does not match its digest, or is a broken zip.

    Args:
        path: Finalized checkpoint file.
        expected_sha256: Lowercase hexadecimal SHA-256 the manifest declares for the file.

    Raises:
        ArtifactFileMissingError: If the path is not a regular file.
        ArtifactChecksumError: If the digest differs, or the zip is truncated or corrupt.
    """
    file = Path(path)
    if not file.is_file():
        raise ArtifactFileMissingError(f"checkpoint file is missing: {file}")
    actual = file_sha256(file)
    if actual != expected_sha256:
        raise ArtifactChecksumError(
            f"checkpoint sha256:{actual} does not match the manifest's sha256:{expected_sha256}"
        )
    if file.suffix == ".zip":
        try:
            with zipfile.ZipFile(file) as archive:
                bad = archive.testzip()
        except zipfile.BadZipFile as error:
            raise ArtifactChecksumError(f"checkpoint is not a readable zip: {error}") from error
        if bad is not None:
            raise ArtifactChecksumError(f"checkpoint member {bad!r} fails its CRC")


__all__ = ["validate_durable_checkpoint"]
