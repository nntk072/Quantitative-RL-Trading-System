"""Focused experiment run execution checkpoint lineage services."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import sys
import zipfile
from typing import Any

from artifacts.layout import ExperimentRunArtifactLayout
from experiments.runs.constants import ROOT
from experiments.runs.source_snapshot import sha256_file, verify_experiment_run_source_snapshot
from experiments.runs.state_store import read_manifest


def latest_resumable_checkpoint(
    experiment_run_out: pathlib.Path,
    key: str,
    previous_attempt: int,
    fingerprint: str,
    max_steps: int | None = None,
    resume_id: str | None = None,
) -> pathlib.Path | None:
    """Return the newest intact PPO checkpoint of a verified interrupted attempt.

    When ``resume_id`` is given, the interrupted attempt must have recorded that same resume
    identity in its provenance. A missing or different recorded identity refuses the checkpoint,
    because a backend or performance-profile change makes exact resume invalid.

    Args:
        experiment_run_out: Experiment run output directory.
        key: Run key whose checkpoints are searched.
        previous_attempt: Interrupted attempt number to search.
        fingerprint: Experiment run fingerprint the checkpoint must match.
        max_steps: Optional upper bound on the checkpoint's step count.
        resume_id: Resume identity the interrupted attempt must match; ``None`` skips the check.

    Returns:
        The checkpoint path, or ``None`` when the attempt has no intact checkpoint within the bound.
    """
    attempt_out = ExperimentRunArtifactLayout(experiment_run_out).attempt(key, previous_attempt)
    try:
        provenance = json.loads(
            (attempt_out / "attempt_provenance.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if (
        not isinstance(provenance, dict)
        or provenance.get("experiment_run_fingerprint") != fingerprint
        or provenance.get("run_key") != key
        or provenance.get("attempt") != previous_attempt
    ):
        return None
    if resume_id is not None and provenance.get("resume_id") != resume_id:
        return None
    checkpoints: list[tuple[int, pathlib.Path]] = []
    for path in attempt_out.rglob("ppo_ckpt_*_steps.zip"):
        match = re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", path.name)
        if match:
            step = int(match.group(1))
            if max_steps is None or step <= max_steps:
                checkpoints.append((step, path))
    if max_steps is None:
        latest = list(attempt_out.rglob("ppo_latest.zip"))
        checkpoints.extend((0, path) for path in latest)
    for _step, path in sorted(checkpoints, key=lambda item: item[0], reverse=True):
        try:
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    if archive.testzip() is None:
                        return path
        except (OSError, zipfile.BadZipFile):
            continue
    return None


def validate_initial_checkpoints(
    map_path: pathlib.Path | None, jobs: list[dict[str, Any]], target_steps: int
) -> dict[str, dict[str, Any]]:
    """Validate the explicit parent-experiment-run checkpoint map for a new lineage run.

    Each entry is checked against its source experiment run: identity, attempt provenance, checksum, zip integrity,
    numbered PPO filename, and step budget.

    Args:
        map_path: Checkpoint map JSON file, or ``None``.
        jobs: Jobs of the new run; the map must cover their keys exactly.
        target_steps: Timestep budget of the new run.

    Returns:
        Validated entries keyed by run key; empty when ``map_path`` is ``None``.

    Raises:
        ValueError: When the map is malformed, does not cover the jobs' keys, or any source run, attempt, checkpoint,
            checksum, or step count fails its check.
    """
    if map_path is None:
        return {}
    raw = json.loads(map_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("initial checkpoint map must use schema_version=1")
    entries = raw.get("checkpoints")
    if not isinstance(entries, list):
        raise ValueError("initial checkpoint map must contain a checkpoints list")
    expected = {str(job["key"]): job for job in jobs}
    by_key: dict[str, dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("initial checkpoint entries must be mappings")
        key = str(item.get("key", ""))
        if key not in expected or key in by_key:
            raise ValueError(f"initial checkpoint map has unknown or duplicate run key: {key}")
        parent_dir_raw = item.get("source_experiment_run_dir")
        checkpoint_raw = item.get("checkpoint_path")
        if not isinstance(parent_dir_raw, str) or not isinstance(checkpoint_raw, str):
            raise ValueError(f"initial checkpoint paths are missing for {key}")
        parent_dir = pathlib.Path(parent_dir_raw)
        if not parent_dir.is_absolute():
            parent_dir = map_path.parent / parent_dir
        parent_dir = parent_dir.resolve()
        parent_artifacts = ExperimentRunArtifactLayout(parent_dir)
        parent_manifest_path = parent_artifacts.manifest
        try:
            parent_manifest = read_manifest(parent_manifest_path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read source experiment run manifest for {key}") from exc
        source_fingerprint = str(item.get("source_experiment_run_fingerprint", ""))
        if parent_manifest.get("fingerprint") != source_fingerprint:
            raise ValueError(f"source experiment run fingerprint mismatch for {key}")
        if item.get("source_experiment_run_id") not in (None, parent_dir.name):
            raise ValueError(f"source experiment run ID mismatch for {key}")
        source_git_sha = str(parent_manifest.get("git_sha", ""))
        if item.get("source_experiment_run_git_sha") not in (None, source_git_sha):
            raise ValueError(f"source experiment run revision mismatch for {key}")
        source_budget = int(parent_manifest.get("timesteps", 0))
        if item.get("source_requested_timesteps") not in (None, source_budget):
            raise ValueError(f"source experiment run budget mismatch for {key}")
        parent_jobs = [job for job in parent_manifest.get("jobs", []) if job.get("key") == key]
        if len(parent_jobs) != 1:
            raise ValueError(f"source experiment run does not contain exactly one {key}")
        parent_job = parent_jobs[0]
        expected_job = expected[key]
        if (parent_job.get("variant"), parent_job.get("seed")) != (
            expected_job["variant"],
            expected_job["seed"],
        ):
            raise ValueError(f"source experiment run identity mismatch for {key}")
        attempt = int(item.get("source_attempt", 0))
        latest_attempt = int(parent_job.get("attempts", 0))
        if attempt < 1 or attempt > latest_attempt:
            raise ValueError(
                f"source attempt is outside recorded experiment run attempts for {key}"
            )
        attempt_dir = parent_artifacts.attempt(key, attempt)
        provenance_path = attempt_dir / "attempt_provenance.json"
        if not provenance_path.is_file():
            raise ValueError(f"source attempt provenance is missing for {key}")
        provenance_sha = sha256_file(provenance_path)
        if provenance_sha != item.get("source_attempt_provenance_sha256"):
            raise ValueError(f"source attempt provenance hash mismatch for {key}")
        provenance = read_manifest(provenance_path)
        provenance_identity = provenance.get("identity")
        provenance_fingerprint = (
            hashlib.sha256(json.dumps(provenance_identity, sort_keys=True).encode()).hexdigest()
            if isinstance(provenance_identity, dict)
            else ""
        )
        if (
            provenance.get("experiment_run_fingerprint") != source_fingerprint
            or provenance_fingerprint != source_fingerprint
            or provenance.get("run_key") != key
            or provenance.get("attempt") != attempt
            or provenance.get("variant") != expected_job["variant"]
            or provenance.get("seed") != expected_job["seed"]
        ):
            raise ValueError(f"source attempt provenance identity mismatch for {key}")
        checkpoint = pathlib.Path(checkpoint_raw)
        if not checkpoint.is_absolute():
            checkpoint = map_path.parent / checkpoint
        checkpoint = checkpoint.resolve()
        try:
            checkpoint.relative_to(attempt_dir.resolve())
        except ValueError:
            raise ValueError(
                f"source checkpoint is outside the recorded attempt for {key}"
            ) from None
        match = re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", checkpoint.name)
        if match is None:
            raise ValueError(f"source checkpoint must be a numbered PPO checkpoint for {key}")
        source_steps = int(match.group(1))
        if source_steps != int(item.get("source_num_timesteps", -1)):
            raise ValueError(f"source checkpoint step metadata mismatch for {key}")
        if source_steps > int(provenance.get("requested_timesteps", 0)):
            raise ValueError(f"source checkpoint exceeds its parent budget for {key}")
        if source_steps <= 0 or source_steps > target_steps:
            raise ValueError(f"source checkpoint step count is outside target budget for {key}")
        checkpoint_sha = sha256_file(checkpoint)
        if checkpoint_sha != item.get("checkpoint_sha256") or not zipfile.is_zipfile(checkpoint):
            raise ValueError(f"source checkpoint is corrupt or hash-mismatched for {key}")
        with zipfile.ZipFile(checkpoint) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"source checkpoint zip CRC check failed for {key}")
            try:
                checkpoint_data = json.loads(archive.read("data"))
            except (KeyError, ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"source checkpoint metadata is unreadable for {key}") from exc
        if (
            not isinstance(checkpoint_data, dict)
            or checkpoint_data.get("num_timesteps") != source_steps
        ):
            raise ValueError(f"source checkpoint step count disagrees with its filename for {key}")
        by_key[key] = {
            "key": key,
            "source_experiment_run_dir": str(parent_dir),
            "source_experiment_run_id": parent_dir.name,
            "source_experiment_run_git_sha": source_git_sha,
            "source_requested_timesteps": source_budget,
            "source_experiment_run_fingerprint": source_fingerprint,
            "source_attempt": attempt,
            "source_attempt_provenance_sha256": provenance_sha,
            "source_num_timesteps": source_steps,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
        }
    missing = set(expected) - set(by_key)
    if missing:
        raise ValueError(f"initial checkpoint map is missing run keys: {sorted(missing)}")
    return by_key


def build_initial_checkpoint_map(
    source_experiment_run_dirs: list[pathlib.Path],
    required_keys: set[str],
    target_steps: int,
) -> dict[str, Any]:
    """Build the checksummed parent-lineage map of incomplete runs from their source experiment runs.

    Args:
        source_experiment_run_dirs: Source experiment run directories, each with a verified source snapshot.
        required_keys: Run keys the map must cover exactly.
        target_steps: Timestep budget of the successor run.

    Returns:
        Mapping with ``schema_version`` 1 and the sorted checkpoint records.

    Raises:
        ValueError: When a source snapshot is missing, unreadable, invalid, or inconsistent, a fingerprint is missing, or
            the source runs do not cover the required keys exactly.
    """
    records: dict[str, dict[str, Any]] = {}
    for source_dir_raw in source_experiment_run_dirs:
        source_dir = source_dir_raw.resolve()
        source_artifacts = ExperimentRunArtifactLayout(source_dir)
        manifest = read_manifest(source_artifacts.manifest)
        snapshot = manifest.get("source_snapshot")
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("path"), str):
            raise ValueError(f"source experiment run snapshot is missing: {source_dir}")
        snapshot_path = source_artifacts.recovery_checkpoint(snapshot["path"])
        if snapshot_path.parent != source_dir:
            raise ValueError(f"source snapshot path escapes experiment run: {source_dir}")
        valid, reason = verify_experiment_run_source_snapshot(snapshot_path, snapshot)
        if not valid:
            raise ValueError(f"source experiment run snapshot is invalid: {reason}")
        try:
            with zipfile.ZipFile(snapshot_path) as archive:
                archived_source = json.loads(archive.read("source_manifest.json"))
        except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
            raise ValueError(
                f"source experiment run snapshot manifest is unreadable: {source_dir}"
            ) from exc
        if archived_source.get("files") != manifest.get("source_hashes") or archived_source.get(
            "git_sha"
        ) != manifest.get("git_sha"):
            raise ValueError(f"source experiment run snapshot/manifest disagree: {source_dir}")
        fingerprint = str(manifest.get("fingerprint", ""))
        if not fingerprint:
            raise ValueError(f"source experiment run fingerprint is missing: {source_dir}")
        for job in manifest.get("jobs", []):
            key = str(job.get("key", ""))
            if key not in required_keys:
                continue
            latest_attempt = int(job.get("attempts", 0))
            if latest_attempt < 1:
                continue
            attempt = 0
            checkpoint = None
            for candidate_attempt in range(latest_attempt, 0, -1):
                candidate_checkpoint = latest_resumable_checkpoint(
                    source_dir, key, candidate_attempt, fingerprint, max_steps=target_steps
                )
                if candidate_checkpoint is not None:
                    attempt = candidate_attempt
                    checkpoint = candidate_checkpoint
                    break
            if checkpoint is None:
                continue
            match = re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", checkpoint.name)
            if match is None:
                continue
            provenance_path = source_artifacts.attempt(key, attempt) / "attempt_provenance.json"
            candidate = {
                "key": key,
                "source_experiment_run_dir": str(source_dir),
                "source_experiment_run_id": source_dir.name,
                "source_experiment_run_git_sha": str(manifest.get("git_sha", "")),
                "source_requested_timesteps": int(manifest.get("timesteps", 0)),
                "source_experiment_run_fingerprint": fingerprint,
                "source_attempt": attempt,
                "source_attempt_provenance_sha256": sha256_file(provenance_path),
                "source_num_timesteps": int(match.group(1)),
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256_file(checkpoint),
            }
            previous = records.get(key)
            if (
                previous is None
                or candidate["source_num_timesteps"] > previous["source_num_timesteps"]
            ):
                records[key] = candidate
    missing = required_keys - set(records)
    extra = set(records) - required_keys
    if missing or extra:
        raise ValueError(
            f"source experiment runs do not cover required keys exactly; missing={sorted(missing)} "
            f"extra={sorted(extra)}"
        )
    return {"schema_version": 1, "checkpoints": [records[key] for key in sorted(records)]}


def archive_initial_checkpoints(
    experiment_run_out: pathlib.Path, checkpoints: dict[str, dict[str, Any]]
) -> dict[str, pathlib.Path]:
    """Copy the validated bootstrap checkpoints into the successor experiment run and verify each copy.

    Args:
        experiment_run_out: Successor experiment run output directory.
        checkpoints: Validated checkpoint entries keyed by run key, with their source paths and checksums.

    Returns:
        Mapping from run key to the archived checkpoint path.

    Raises:
        RuntimeError: When a copied checkpoint does not match its expected checksum.
    """
    archived: dict[str, pathlib.Path] = {}
    for key, checkpoint in checkpoints.items():
        destination = ExperimentRunArtifactLayout(experiment_run_out).bootstrap_checkpoint(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_sha = str(checkpoint["checkpoint_sha256"])
        if destination.is_file():
            if sha256_file(destination) != expected_sha:
                raise RuntimeError(f"archived bootstrap checkpoint changed for {key}")
        else:
            shutil.copy2(pathlib.Path(str(checkpoint["checkpoint_path"])), destination)
            if sha256_file(destination) != expected_sha:
                destination.unlink(missing_ok=True)
                raise RuntimeError(f"bootstrap checkpoint copy failed verification for {key}")
        archived[key] = destination
    return archived


def choose_resume_checkpoint(
    experiment_run_out: pathlib.Path,
    key: str,
    previous_attempt: int | None,
    fingerprint: str,
    archived_bootstrap: dict[str, pathlib.Path],
    resume_id: str | None = None,
) -> tuple[pathlib.Path | None, str | None]:
    """Choose the checkpoint a run key resumes from: its own interrupted attempt first, then its verified parent input.

    An interrupted attempt is reused only when its recorded resume identity equals ``resume_id``.
    Without a resume identity for the job, no interrupted-attempt checkpoint is reused.

    Args:
        experiment_run_out: Experiment run output directory.
        key: Run key being resumed.
        previous_attempt: Interrupted attempt number, or ``None`` when there is none.
        fingerprint: Experiment run fingerprint the checkpoint must match.
        archived_bootstrap: Archived parent checkpoints keyed by run key.
        resume_id: Resume identity the interrupted attempt must match; ``None`` skips the attempt.

    Returns:
        ``(checkpoint_path, source)`` where ``source`` is ``interrupted_experiment_run_attempt`` or
        ``parent_experiment_run_checkpoint``; ``(None, None)`` when neither exists.
    """
    if previous_attempt is not None and resume_id is not None:
        checkpoint = latest_resumable_checkpoint(
            experiment_run_out, key, previous_attempt, fingerprint, resume_id=resume_id
        )
        if checkpoint is not None:
            return checkpoint, "interrupted_experiment_run_attempt"
    checkpoint = archived_bootstrap.get(key)
    if checkpoint is not None:
        return checkpoint, "parent_experiment_run_checkpoint"
    return None, None


def verify_initial_checkpoint_models(
    archived: dict[str, pathlib.Path], lineage: dict[str, dict[str, Any]]
) -> dict[str, int]:
    """Deserialize the migrated PPO checkpoints on CPU and check that their saved step counts match the lineage.

    Args:
        archived: Archived checkpoint paths keyed by run key.
        lineage: Validated lineage entries keyed by run key, each with its expected step count.

    Returns:
        The loaded step count for each run key.

    Raises:
        ValueError: When a loaded checkpoint's step count differs from the lineage's expected count.
    """
    import gc

    root_path = str(ROOT)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    from learning.rl.checkpoint import load_sb3_checkpoint

    loaded_steps: dict[str, int] = {}
    for key, path in archived.items():
        model = load_sb3_checkpoint(path, device="cpu")
        actual_steps = int(model.num_timesteps)
        expected_steps = int(lineage[key]["source_num_timesteps"])
        if actual_steps != expected_steps:
            raise ValueError(
                f"loaded checkpoint step mismatch for {key}: "
                f"expected {expected_steps}, got {actual_steps}"
            )
        loaded_steps[key] = actual_steps
        del model
        gc.collect()
    return loaded_steps
