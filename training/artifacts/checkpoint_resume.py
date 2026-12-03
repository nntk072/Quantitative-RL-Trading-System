"""Identity receipts for checkpoints that may be resumed after interruption."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from artifacts.atomic import write_text_atomic

RECEIPT_SCHEMA_VERSION = "training-checkpoint-receipt-v1"


def build_checkpoint_identity(
    *,
    campaign_id: str,
    arm: str,
    source_commit: str,
    config_sha256: str,
    data_manifest_sha256: str,
    phase: str,
    seed: int,
    fold: int | None,
    requested_transitions: int,
) -> dict[str, Any]:
    """Build the exact source/config/fit identity shared by training and dispatch."""
    if not campaign_id or not arm:
        raise ValueError("checkpoint identity requires a campaign and registered arm")
    if len(data_manifest_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in data_manifest_sha256
    ):
        raise ValueError("checkpoint identity requires a lowercase data manifest SHA-256")
    if phase not in {"train_seed", "walk_forward_fold"}:
        raise ValueError(f"unsupported resumable training phase: {phase!r}")
    if (phase == "train_seed") != (fold is None):
        raise ValueError("checkpoint fold identity does not match its training phase")
    steps = int(requested_transitions)
    if steps <= 0:
        raise ValueError("checkpoint budget must be positive")
    return {
        "campaign_id": str(campaign_id),
        "arm": str(arm),
        "source_commit": str(source_commit),
        "config_sha256": str(config_sha256),
        "data_manifest_sha256": str(data_manifest_sha256),
        "phase": phase,
        "seed": int(seed),
        "fold": None if fold is None else int(fold),
        "requested_transitions": steps,
    }


def checkpoint_receipt_path(checkpoint_path: Path) -> Path:
    """Return the sidecar path associated with one SB3 checkpoint archive."""
    return Path(f"{checkpoint_path}.json")


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_checkpoint_receipt(
    checkpoint_path: Path,
    *,
    expected_identity: Mapping[str, Any],
    maximum_timesteps: int,
) -> dict[str, Any]:
    """Fail closed unless a checkpoint is intact, identity-matched, and in budget."""
    checkpoint_path = Path(checkpoint_path)
    try:
        receipt = json.loads(checkpoint_receipt_path(checkpoint_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"checkpoint receipt is missing or unreadable: {checkpoint_path}") from exc
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION
        or receipt.get("checkpoint") != checkpoint_path.name
        or receipt.get("identity") != dict(expected_identity)
    ):
        raise ValueError("checkpoint receipt identity does not match the requested fit")
    try:
        steps = int(receipt["num_timesteps"])
        expected_digest = str(receipt["checkpoint_sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("checkpoint receipt has invalid step or hash metadata") from exc
    if steps <= 0 or steps > int(maximum_timesteps):
        raise ValueError("checkpoint step count is outside the registered training budget")
    if not checkpoint_path.is_file() or _file_sha256(checkpoint_path) != expected_digest:
        raise ValueError("checkpoint content hash differs from its receipt")
    try:
        with ZipFile(checkpoint_path) as archive:
            bad_member = archive.testzip()
    except (BadZipFile, OSError) as exc:
        raise ValueError(f"checkpoint archive is unreadable: {checkpoint_path}") from exc
    if bad_member is not None:
        raise ValueError(f"checkpoint archive has a corrupt member: {bad_member}")
    return receipt


def select_latest_verified_checkpoint(
    directory: Path,
    *,
    expected_identity: Mapping[str, Any],
    maximum_timesteps: int,
) -> Path | None:
    """Return the highest-step valid checkpoint, skipping corrupt or foreign files."""
    candidates: list[tuple[int, int, Path]] = []
    for path in Path(directory).glob("*.zip"):
        try:
            receipt = validate_checkpoint_receipt(
                path,
                expected_identity=expected_identity,
                maximum_timesteps=maximum_timesteps,
            )
        except ValueError:
            continue
        numbered_checkpoint = path.name != "ppo_latest.zip"
        candidates.append((int(receipt["num_timesteps"]), int(numbered_checkpoint), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1], item[2].name))[2]


def write_checkpoint_receipt(
    checkpoint_path: Path,
    *,
    identity: Mapping[str, Any],
    num_timesteps: int,
) -> dict[str, Any]:
    """Record identity and content hash only after a complete readable ZIP exists."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint archive is missing: {checkpoint_path}")
    try:
        with ZipFile(checkpoint_path) as archive:
            if not archive.infolist():
                raise ValueError(f"checkpoint archive is empty: {checkpoint_path}")
    except (BadZipFile, OSError) as exc:
        raise ValueError(f"checkpoint archive is unreadable: {checkpoint_path}") from exc
    steps = int(num_timesteps)
    if steps <= 0:
        raise ValueError("checkpoint timestep count must be positive")
    digest = _file_sha256(checkpoint_path)
    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": digest,
        "num_timesteps": steps,
        "identity": dict(identity),
    }
    write_text_atomic(
        checkpoint_receipt_path(checkpoint_path),
        json.dumps(receipt, sort_keys=True, indent=2),
    )
    return receipt
