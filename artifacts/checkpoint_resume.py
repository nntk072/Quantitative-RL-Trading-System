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
RESUMABLE_RECEIPT_SCHEMA_VERSION = "training-checkpoint-receipt-v2"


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
    """Build the exact source/config/fit identity shared by training and dispatch.

    Args:
        campaign_id: Stable identifier for the campaign run.
        arm: Registered research arm owning this fit.
        source_commit: Frozen source revision assigned to the campaign.
        config_sha256: SHA-256 digest of the arm configuration.
        data_manifest_sha256: SHA-256 digest of the input data manifest.
        phase: Registered training phase for this fit.
        seed: Random seed assigned to this fit.
        fold: Walk-forward fold index, when the fit belongs to a fold.
        requested_transitions: Registered transition budget for the fit.

    Returns:
        Identity mapping with every field normalized to ``str`` or ``int``.

    Raises:
        ValueError: If the campaign or arm is empty, the data manifest digest is
            not 64 lowercase hex characters, the phase is not ``train_seed`` or
            ``walk_forward_fold``, ``fold`` is set for ``train_seed`` (or missing
            for ``walk_forward_fold``), or the transition budget is not positive.
    """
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
    """Return the sidecar path associated with one SB3 checkpoint archive.

    Args:
        checkpoint_path: Checkpoint archive associated with the receipt.

    Returns:
        ``checkpoint_path`` with ``.json`` appended to its full file name.
    """
    return Path(f"{checkpoint_path}.json")


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all at once.

    Args:
        path: File to hash, read in 1 MiB chunks.

    Returns:
        Lowercase SHA-256 hex digest of the file contents.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


#: Likely cause of each identity field that can differ between a checkpoint and the current fit.
_IDENTITY_CAUSES = {
    "config_sha256": "campaign config file changed since the checkpoint was written",
    "data_manifest_sha256": "data manifest changed since the checkpoint was written",
    "source_commit": "source commit changed since the checkpoint was written",
    "phase": "checkpoint belongs to a different phase of the campaign",
    "seed": "checkpoint belongs to a different seed",
    "fold": "checkpoint belongs to a different walk-forward fold",
    "requested_transitions": "requested step budget changed",
}


def checkpoint_identity_differences(recorded: Any, expected: Mapping[str, Any]) -> list[str]:
    """Name each identity field whose recorded value differs from the expected one.

    Args:
        recorded: Identity stored in the checkpoint receipt, or ``None`` when unreadable.
        expected: Identity the current fit requires.

    Returns:
        One ``field: recorded=... expected=... (likely cause)`` line per differing field.
    """
    if not isinstance(recorded, Mapping):
        return ["receipt identity is missing or not an object"]
    lines = []
    for field in sorted(set(recorded) | set(expected)):
        recorded_value = recorded.get(field, "<absent>")
        expected_value = expected.get(field, "<absent>")
        if recorded_value == expected_value:
            continue
        cause = _IDENTITY_CAUSES.get(field, "identity field differs")
        lines.append(f"{field}: recorded={recorded_value!r} expected={expected_value!r} ({cause})")
    return lines


def validate_checkpoint_receipt(
    checkpoint_path: Path,
    *,
    expected_identity: Mapping[str, Any],
    maximum_timesteps: int,
    require_training_runtime: bool = True,
    accept_identity_mismatch: bool = False,
) -> dict[str, Any]:
    """Fail closed unless a checkpoint is intact, identity-matched, and in budget.

    Args:
        checkpoint_path: Checkpoint archive associated with the receipt.
        expected_identity: Registered checkpoint identity expected by the caller.
        maximum_timesteps: Largest timestep count allowed by the registered budget.
        require_training_runtime: Reject receipts that carry no resumable runtime sidecar.
        accept_identity_mismatch: Skip only the identity comparison, so the caller can
            resume a checkpoint whose recorded identity differs. Every other check still applies.

    Returns:
        The parsed receipt.

    Raises:
        ValueError: If the receipt is missing, unreadable, or for a different
            checkpoint or identity (the message names each differing field); lacks required
            runtime state; has invalid step or hash metadata; has a step count outside
            ``(0, maximum_timesteps]``; or the checkpoint or runtime file hash or ZIP integrity
            check fails.
    """
    checkpoint_path = Path(checkpoint_path)
    try:
        receipt = json.loads(checkpoint_receipt_path(checkpoint_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"checkpoint receipt is missing or unreadable: {checkpoint_path}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema_version") not in {
        RECEIPT_SCHEMA_VERSION,
        RESUMABLE_RECEIPT_SCHEMA_VERSION,
    }:
        raise ValueError(
            "checkpoint receipt identity does not match the requested fit: unsupported schema"
        )
    if receipt.get("checkpoint") != checkpoint_path.name:
        raise ValueError(
            "checkpoint receipt identity does not match the requested fit: different checkpoint file"
        )
    if receipt.get("identity") != dict(expected_identity) and not accept_identity_mismatch:
        differences = checkpoint_identity_differences(receipt.get("identity"), expected_identity)
        raise ValueError(
            "checkpoint receipt identity does not match the requested fit: "
            + "; ".join(differences)
        )
    if receipt.get("schema_version") != RESUMABLE_RECEIPT_SCHEMA_VERSION:
        if require_training_runtime:
            raise ValueError("checkpoint receipt has no resumable training runtime state")
    else:
        runtime_name = receipt.get("training_runtime")
        runtime_digest = receipt.get("training_runtime_sha256")
        if not isinstance(runtime_name, str) or Path(runtime_name).name != runtime_name:
            raise ValueError("checkpoint receipt has an invalid runtime state path")
        if not isinstance(runtime_digest, str) or len(runtime_digest) != 64:
            raise ValueError("checkpoint receipt has an invalid runtime state digest")
        runtime_path = checkpoint_path.parent / runtime_name
        if not runtime_path.is_file() or _file_sha256(runtime_path) != runtime_digest:
            raise ValueError("checkpoint runtime content differs from its receipt")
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
    accept_identity_mismatch: bool = False,
) -> Path | None:
    """Return the highest-step valid checkpoint, skipping corrupt or foreign files.

    Args:
        directory: Directory searched for verified checkpoint archives.
        expected_identity: Registered checkpoint identity expected by the caller.
        maximum_timesteps: Largest timestep count allowed by the registered budget.
        accept_identity_mismatch: Also accept checkpoints whose identity differs; the caller
            is responsible for reporting the differences.

    Returns:
        The valid checkpoint with the most timesteps (a numbered file beats
        ``ppo_latest.zip`` on ties), or ``None`` when no valid candidate exists.
    """
    candidates: list[tuple[int, int, Path]] = []
    for path in Path(directory).glob("*.zip"):
        try:
            receipt = validate_checkpoint_receipt(
                path,
                expected_identity=expected_identity,
                maximum_timesteps=maximum_timesteps,
                require_training_runtime=True,
                accept_identity_mismatch=accept_identity_mismatch,
            )
        except ValueError:
            continue
        # Tie-break: a numbered checkpoint outranks ppo_latest.zip at the same step count.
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
    training_runtime_sha256: str | None = None,
) -> dict[str, Any]:
    """Record identity and content hash only after a complete readable ZIP exists.

    Args:
        checkpoint_path: Checkpoint archive associated with the receipt.
        identity: Registered identity metadata written into the receipt.
        num_timesteps: Number of environment transitions represented by the checkpoint.
        training_runtime_sha256: Expected digest of the ``.runtime`` sidecar; when
            given, the receipt is written in the resumable schema.

    Returns:
        The receipt written next to the checkpoint.

    Raises:
        FileNotFoundError: If the checkpoint archive does not exist.
        ValueError: If the archive is unreadable or empty, the timestep count is
            not positive, or the runtime sidecar is missing or differs from its digest.
    """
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
    resumable = training_runtime_sha256 is not None
    runtime_path = Path(f"{checkpoint_path}.runtime")
    if resumable and (
        not runtime_path.is_file() or _file_sha256(runtime_path) != training_runtime_sha256
    ):
        raise ValueError("training runtime sidecar is missing or differs from its digest")
    receipt = {
        "schema_version": (
            RESUMABLE_RECEIPT_SCHEMA_VERSION if resumable else RECEIPT_SCHEMA_VERSION
        ),
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": digest,
        "num_timesteps": steps,
        "identity": dict(identity),
    }
    if resumable:
        receipt["training_runtime"] = runtime_path.name
        receipt["training_runtime_sha256"] = training_runtime_sha256
    write_text_atomic(
        checkpoint_receipt_path(checkpoint_path),
        json.dumps(receipt, sort_keys=True, indent=2),
    )
    return receipt


def build_studio_checkpoint_identity(
    *,
    campaign_id: str,
    arm: str,
    source_commit: str,
    config_sha256: str,
    data_manifest_sha256: str,
    seed: int,
    requested_transitions: int,
    run_relative_path: str,
    resolved_config_sha256: str,
    snapshot_sha256: str,
    algorithm: str,
    architecture: str,
    variant: str | None,
    development_start: str,
    development_end: str,
) -> dict[str, Any]:
    """Bind a resumable Studio fit to its original run and resolved development contract.

    Args:
        campaign_id: Registered campaign identifier.
        arm: Study arm associated with the run.
        source_commit: Source revision associated with the registered run.
        config_sha256: Expected SHA-256 of the configuration.
        data_manifest_sha256: Expected digest of the registered data manifest.
        seed: Random seed recorded in the run identity.
        requested_transitions: Number of training transitions in the registered run.
        run_relative_path: Run directory relative to the repository.
        resolved_config_sha256: Digest of the resolved configuration snapshot.
        snapshot_sha256: Digest of the immutable configuration snapshot.
        algorithm: Algorithm recorded in the resolved run configuration.
        architecture: Policy architecture recorded in the run identity.
        variant: Registered model variant identifier.
        development_start: Start of the registered development interval.
        development_end: End of the registered development interval.

    Returns:
        Identity fields required to resume the same Studio fit.
    """
    identity = build_checkpoint_identity(
        campaign_id=campaign_id,
        arm=arm,
        source_commit=source_commit,
        config_sha256=config_sha256,
        data_manifest_sha256=data_manifest_sha256,
        phase="train_seed",
        seed=seed,
        fold=None,
        requested_transitions=requested_transitions,
    )
    identity["studio_scope"] = {
        "schema": "studio-checkpoint-scope-v1",
        "run": run_relative_path,
        "resolved_config_sha256": resolved_config_sha256,
        "snapshot_sha256": snapshot_sha256,
        "algorithm": algorithm,
        "architecture": architecture,
        "variant": variant,
        "development_start": development_start,
        "development_end": development_end,
    }
    return identity


def copy_checkpoint_artifact(source: Path, destination: Path, expected_sha256: str) -> None:
    """Copy a pinned checkpoint without modifying its source or publishing partial bytes.

    Args:
        source: Original artifact or source file to read.
        destination: New destination for the copied or restored artifacts.
        expected_sha256: Expected SHA-256 digest of the input artifact.
    """
    import os
    import shutil
    import tempfile

    if not source.is_file() or _file_sha256(source) != expected_sha256:
        raise ValueError("best checkpoint differs from its pinned identity")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        if _file_sha256(Path(temporary)) != expected_sha256:
            raise ValueError("best checkpoint changed during copy")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_fit_stop_latch(path: Path, *, reason: str, timestep: int) -> None:
    """Persist a terminal fit state before control returns to the training runner.

    Args:
        path: Path to the input or output artifact.
        reason: Reason recorded for the terminal state.
        timestep: Training transition count at the stop boundary.
    """
    from artifacts.atomic import write_json_atomic

    if not path.exists():
        write_json_atomic(
            path,
            {"schema": "fit-stop-latch-v1", "reason": reason, "timestep": int(timestep)},
            default=None,
        )
