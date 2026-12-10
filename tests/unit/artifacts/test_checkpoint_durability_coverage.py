"""Durable checkpoint validation: non-zip files skip the zip check, and a zip member with a bad CRC is refused."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from artifacts.checkpoint_durability import validate_durable_checkpoint
from artifacts.integrity import ArtifactChecksumError


def test_non_zip_checkpoint_with_matching_digest_is_accepted(tmp_path: Path) -> None:
    payload = b"not a zip container, only digest-checked"
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(payload)

    validate_durable_checkpoint(checkpoint, expected_sha256=hashlib.sha256(payload).hexdigest())


def test_zip_member_with_bad_crc_is_refused(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("data.pkl", b"checkpoint-payload-bytes")
    raw = bytearray(buffer.getvalue())
    # Flip one stored payload byte; the central directory stays intact, so only the CRC fails.
    raw[raw.index(b"checkpoint-payload-bytes")] ^= 0xFF
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(bytes(raw))

    with pytest.raises(ArtifactChecksumError, match="data.pkl.*fails its CRC"):
        validate_durable_checkpoint(
            checkpoint, expected_sha256=hashlib.sha256(bytes(raw)).hexdigest()
        )
