"""Re-admit a terminal attempt under the current artifact validator, as a separate evidence record.

The job record in ``experiment_run.json`` is never rewritten: its status, exit code and failure reason
stay as they were when the attempt ended. A reverification is written as a new file under
``reports/attempt_reverifications/``. It records the validator's verdict, the validator source hash and
the job record it refers to, so the original failure and the later admission both stay on record.
"""

from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

from experiments.runs.artifact_validation import verify_run_artifacts
from experiments.runs.source_snapshot import sha256_file

REVERIFICATION_DIR = "reports/attempt_reverifications"
VALIDATOR_PATH = pathlib.Path(__file__).resolve().parent / "artifact_validation.py"


def reverify_attempt(experiment_run_dir: pathlib.Path, run_key: str) -> dict[str, Any]:
    """Run the current validator on the last attempt of one job and describe the result.

    Args:
        experiment_run_dir: Folder holding ``experiment_run.json`` and ``runs/attempts``.
        run_key: Job key, such as ``variant__seed42``.

    Returns:
        The reverification record. Nothing is written by this function.

    Raises:
        KeyError: If the run has no job with this key.
    """
    record_path = experiment_run_dir / "experiment_run.json"
    run = json.loads(record_path.read_text(encoding="utf-8"))
    job = next((item for item in run.get("jobs", []) if item.get("key") == run_key), None)
    if job is None:
        raise KeyError(f"experiment run has no job {run_key!r}")
    attempt = int(job["attempts"])
    attempt_dir = experiment_run_dir / "runs" / "attempts" / run_key / f"attempt{attempt}"
    admitted, reason = verify_run_artifacts(
        attempt_dir,
        run_key,
        int(run["timesteps"]),
        expected_fingerprint=str(run["fingerprint"]),
        expected_attempt=attempt,
    )
    return {
        "run_key": run_key,
        "attempt": attempt,
        "attempt_dir": attempt_dir.relative_to(experiment_run_dir).as_posix(),
        "original": {
            "record": "experiment_run.json",
            "record_sha256": sha256_file(record_path),
            "status": job.get("status"),
            "exit_code": job.get("exit_code"),
            "failure_reason": job.get("failure_reason"),
        },
        "admitted": bool(admitted),
        "reason": reason,
        "expected": {
            "timesteps": int(run["timesteps"]),
            "fingerprint": str(run["fingerprint"]),
            "attempt": attempt,
        },
        "validator": {
            "module": "experiments.runs.artifact_validation",
            "sha256": sha256_file(VALIDATOR_PATH),
        },
        "reverified_at": datetime.now(UTC).isoformat(),
        "note": (
            "Supersedes the job status for reading only when admitted is true. The original "
            "job record is unchanged."
        ),
    }


def write_reverification(experiment_run_dir: pathlib.Path, record: dict[str, Any]) -> pathlib.Path:
    """Write one reverification record. An existing record is never overwritten.

    Args:
        experiment_run_dir: Folder holding ``experiment_run.json``.
        record: Output of :func:`reverify_attempt`.

    Returns:
        The path written.

    Raises:
        FileExistsError: If this attempt was already reverified.
    """
    out_dir = experiment_run_dir / REVERIFICATION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{record['run_key']}__attempt{record['attempt']}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


__all__ = ["REVERIFICATION_DIR", "reverify_attempt", "write_reverification"]
