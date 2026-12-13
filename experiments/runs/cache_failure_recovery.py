#!/usr/bin/env python3
"""Requeue only the known cache-path infrastructure failures for resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256
from artifacts.layout import ExperimentRunArtifactLayout

FAILURE_SIGNATURE = "FileExistsError: [Errno 17] File exists:"
CACHE_FAILURE_SIGNATURE = "FileExistsError: [Errno 17] File exists: 'cache'"


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Write a JSON object to the path through the atomic writer.

    Args:
        path: Destination file.
        value: JSON object to write.
    """
    write_json_atomic(path, value, default=None, new_file_mode=0o644)


def _checkpoint_attempt(checkpoint: Path, experiment_run_dir: Path) -> int:
    """Return the attempt number that a checkpoint belongs to.

    Args:
        checkpoint: Checkpoint file under the run's attempt tree.
        experiment_run_dir: Experiment run directory.

    Returns:
        The attempt number recorded in the checkpoint's lineage.

    Raises:
        ValueError: When the checkpoint's lineage does not identify exactly one attempt.
    """
    relative = checkpoint.resolve().relative_to(experiment_run_dir.resolve())
    attempts = [
        int(match.group(1))
        for part in relative.parts
        if (match := re.fullmatch(r"attempt(\d+)", part)) is not None
    ]
    if len(attempts) != 1:
        raise ValueError(f"resume checkpoint has ambiguous attempt lineage: {checkpoint}")
    return attempts[0]


def _write_immutable_backup(path: Path, contents: bytes) -> None:
    """Write backup contents once; an existing backup must hold identical bytes.

    Args:
        path: Backup file to create.
        contents: Bytes to write.

    Raises:
        FileExistsError: When a backup already exists at ``path`` with different contents.
    """
    if path.exists():
        if path.read_bytes() != contents:
            raise FileExistsError(f"recovery backup differs from current evidence: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())


def prepare_experiment_run_resume(experiment_run_dir: Path) -> dict[str, Any]:
    """Prepare a failed experiment run for resume while preserving its original manifest.

    Args:
        experiment_run_dir: Run directory containing the manifest and artifacts.

    Returns:
        Recovery summary with the validated fingerprint, the number of requeued runs, and whether the run was already resumable.

    Raises:
        ValueError: When the manifest, job keys, failed-attempt evidence, checkpoint lineage, or recovery report do not match
            the known cache infrastructure failure signature or the recorded attempt provenance.
        RuntimeError: When the recovery would change the experiment run identity.
    """
    artifacts = ExperimentRunArtifactLayout(experiment_run_dir)
    manifest_path = artifacts.manifest
    original_bytes = manifest_path.read_bytes()
    manifest = json.loads(original_bytes)
    fingerprint = manifest.get("fingerprint")
    jobs = manifest.get("jobs")
    if (
        not isinstance(fingerprint, str)
        or not fingerprint
        or not isinstance(jobs, list)
        or not jobs
    ):
        raise ValueError("expected an experiment run manifest with a fingerprint and jobs")
    job_keys = [job.get("key") for job in jobs if isinstance(job, dict)]
    if len(job_keys) != len(jobs) or any(not isinstance(key, str) or not key for key in job_keys):
        raise ValueError("experiment run jobs must have non-empty string keys")
    if len(job_keys) != len(set(job_keys)):
        raise ValueError("experiment run job keys must be unique")

    failed: list[dict[str, Any]] = []
    checkpoint_steps: list[int] = []
    resume_attempt_by_key: dict[str, int] = {}
    for job in jobs:
        if job.get("status") != "failed":
            continue
        key = str(job.get("key", ""))
        attempt_number = int(job.get("attempts", 0))
        if not key or attempt_number < 1:
            raise ValueError("failed experiment run identity has invalid key/attempt")
        attempt_dir = artifacts.attempt(key, attempt_number)
        log_path = artifacts.worker_log(key, attempt_number)
        provenance_path = attempt_dir / "attempt_provenance.json"
        if not log_path.is_file() or not provenance_path.is_file():
            raise ValueError(f"missing failed-attempt evidence for {key}")
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if (
            FAILURE_SIGNATURE not in log_text
            or CACHE_FAILURE_SIGNATURE not in log_text
            or "market_data/loading/market_data_ingestion.py" not in log_text
        ):
            raise ValueError(f"{key} does not match the known cache infrastructure failure")
        attempt_checkpoints = list(attempt_dir.glob("**/model/ppo_ckpt_*_steps.zip"))
        if attempt_checkpoints:
            raise ValueError(f"failed attempt unexpectedly contains checkpoints for {key}")

        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if (
            provenance.get("attempt") != attempt_number
            or provenance.get("run_key") != key
            or provenance.get("variant") != job.get("variant")
            or provenance.get("seed") != job.get("seed")
        ):
            raise ValueError(f"attempt provenance number mismatch for {key}")
        if provenance.get("experiment_run_fingerprint") != fingerprint:
            raise ValueError(f"attempt fingerprint mismatch for {key}")
        checkpoint_raw = provenance.get("resume_checkpoint")
        checkpoint_hash = provenance.get("resume_checkpoint_sha256")
        if not checkpoint_raw or not checkpoint_hash:
            raise ValueError(f"no verified resume checkpoint recorded for {key}")
        checkpoint = artifacts.recovery_checkpoint(checkpoint_raw)
        if not checkpoint.is_file() or file_sha256(checkpoint) != checkpoint_hash:
            raise ValueError(f"resume checkpoint is missing or changed for {key}")
        checkpoint_attempt = _checkpoint_attempt(checkpoint, experiment_run_dir)
        if checkpoint_attempt >= attempt_number:
            raise ValueError(f"resume checkpoint is not earlier than failed attempt for {key}")
        match = re.search(r"ppo_ckpt_(\d+)_steps\.zip$", checkpoint.name)
        if not match:
            raise ValueError(f"resume checkpoint step is not identifiable for {key}")
        checkpoint_steps.append(int(match.group(1)))
        resume_attempt_by_key[key] = checkpoint_attempt
        failed.append(
            {
                "key": key,
                "attempt": attempt_number,
                "log": str(log_path.relative_to(experiment_run_dir)),
                "log_sha256": file_sha256(log_path),
                "resume_checkpoint": checkpoint_raw,
                "resume_checkpoint_sha256": checkpoint_hash,
                "resume_checkpoint_steps": int(match.group(1)),
                "resume_checkpoint_attempt": checkpoint_attempt,
            }
        )

    if not failed:
        recovery_path = artifacts.report("cache_recovery.json")
        if not recovery_path.is_file():
            return {
                "experiment_run_fingerprint": fingerprint,
                "requeued": 0,
                "already_resumable": True,
            }
        recovery_bytes = recovery_path.read_bytes()
        recovery_report = json.loads(recovery_bytes)
        if recovery_report.get("experiment_run_fingerprint") != fingerprint:
            raise ValueError("cache recovery report fingerprint does not match experiment run")
        jobs_by_key = {str(job.get("key", "")): job for job in jobs}
        corrections: list[dict[str, Any]] = []
        for item in recovery_report.get("requeued_identities", []):
            key = str(item.get("key", ""))
            job = jobs_by_key.get(key)
            if job is None or job.get("status") != "interrupted":
                continue
            attempt_number = int(item.get("attempt", 0))
            log_path = artifacts.worker_log(key, int(item.get("attempt", 0)))
            if str(log_path.relative_to(experiment_run_dir)) != item.get("log"):
                raise ValueError(f"recovery report log path is invalid for {key}")
            if not log_path.is_file() or file_sha256(log_path) != item.get("log_sha256"):
                raise ValueError(f"recovery report log is missing or changed for {key}")
            provenance_path = artifacts.attempt(key, attempt_number) / "attempt_provenance.json"
            if not provenance_path.is_file():
                raise ValueError(f"recovery report provenance is missing for {key}")
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            checkpoint = artifacts.recovery_checkpoint(str(item.get("resume_checkpoint", "")))
            if (
                provenance.get("experiment_run_fingerprint") != fingerprint
                or provenance.get("run_key") != key
                or provenance.get("attempt") != attempt_number
                or provenance.get("resume_checkpoint") != str(checkpoint)
                or provenance.get("resume_checkpoint_sha256")
                != item.get("resume_checkpoint_sha256")
                or not checkpoint.is_file()
                or file_sha256(checkpoint) != item.get("resume_checkpoint_sha256")
            ):
                raise ValueError(f"recovery report checkpoint is missing or changed for {key}")
            checkpoint_attempt = _checkpoint_attempt(checkpoint, experiment_run_dir)
            previous_attempt = job.get("resume_from_attempt")
            if previous_attempt != checkpoint_attempt:
                corrections.append(
                    {
                        "key": key,
                        "previous_resume_from_attempt": previous_attempt,
                        "resume_from_attempt": checkpoint_attempt,
                        "resume_checkpoint": str(checkpoint),
                    }
                )
                job["resume_from_attempt"] = checkpoint_attempt

        if corrections:
            current_manifest_bytes = manifest_path.read_bytes()
            backup_path = artifacts.report(
                "experiment_run_manifest_before_resume_attempt_repair.json"
            )
            _write_immutable_backup(backup_path, current_manifest_bytes)
            report_backup = artifacts.report("cache_recovery_before_resume_attempt_repair.json")
            _write_immutable_backup(report_backup, recovery_bytes)
            recovery_report["resume_attempt_corrections"] = corrections
            recovery_report["resume_attempt_repair_manifest_backup"] = str(
                backup_path.relative_to(experiment_run_dir)
            )
            _atomic_json(manifest_path, manifest)
            _atomic_json(recovery_path, recovery_report)
        return {
            "experiment_run_fingerprint": fingerprint,
            "requeued": 0,
            "resume_attempt_corrections": len(corrections),
            "already_resumable": not corrections,
        }

    backup_path = artifacts.report("experiment_run_manifest_before_cache_recovery.json")
    _write_immutable_backup(backup_path, original_bytes)

    lineage_before = json.dumps(manifest.get("initial_checkpoint_lineage"), sort_keys=True)
    for job in jobs:
        if job.get("status") == "failed":
            job["status"] = "interrupted"
            job["resume_from_attempt"] = resume_attempt_by_key[str(job["key"])]
    if (
        manifest.get("fingerprint") != fingerprint
        or json.dumps(manifest.get("initial_checkpoint_lineage"), sort_keys=True) != lineage_before
    ):
        raise RuntimeError("recovery unexpectedly changed experiment run identity")

    recovery_report = {
        "schema": "aalto.experiment_run_cache_recovery.v1",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "experiment_run_id": experiment_run_dir.name,
        "experiment_run_fingerprint": fingerprint,
        "pre_recovery_manifest": str(backup_path.relative_to(experiment_run_dir)),
        "pre_recovery_manifest_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "classification": (
            "known infrastructure failure before training; all run logs/provenance retained"
        ),
        "requeued_identities": failed,
        "resume_checkpoint_steps_min": min(checkpoint_steps),
        "resume_checkpoint_steps_max": max(checkpoint_steps),
        "identity_changed": False,
    }
    _atomic_json(manifest_path, manifest)
    _atomic_json(artifacts.report("cache_recovery.json"), recovery_report)
    return {
        "experiment_run_fingerprint": fingerprint,
        "requeued": len(failed),
        "already_resumable": False,
    }


def main() -> None:
    """Print the recovery plan for one experiment-run directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_experiment_run_resume(args.experiment_run_dir), sort_keys=True))


if __name__ == "__main__":
    main()
