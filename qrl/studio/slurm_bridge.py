"""Read-only Triton Slurm inventory inspection and safe batch script generator."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

from artifacts.invariants import require, require_positive


def inspect_slurm_inventory() -> dict[str, Any]:
    """Query read-only Slurm partition inventory via ``sinfo`` when available.

    Returns:
        Dictionary with ``available`` flag and parsed ``partitions`` list.
    """
    sinfo = shutil.which("sinfo")
    if sinfo is None:
        return {"available": False, "partitions": []}
    try:
        proc = subprocess.run(
            [sinfo, "-h", "-o", "%P|%a|%l|%D|%t|%G"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0:
            return {"available": True, "partitions": []}
        partitions: list[dict[str, str]] = []
        for line in proc.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 6:
                partitions.append(
                    {
                        "partition": parts[0].strip(),
                        "avail": parts[1].strip(),
                        "timelimit": parts[2].strip(),
                        "nodes": parts[3].strip(),
                        "state": parts[4].strip(),
                        "gres": parts[5].strip(),
                    }
                )
        return {"available": True, "partitions": partitions}
    except Exception:
        return {"available": True, "partitions": []}


def inspect_slurm_jobs() -> dict[str, Any]:
    """Query read-only active Slurm jobs for the current user via ``squeue --me``.

    Never submits, modifies, or cancels any Slurm job.

    Returns:
        Dictionary with ``available`` flag and parsed ``jobs`` list.
    """
    squeue = shutil.which("squeue")
    if squeue is None:
        return {"available": False, "jobs": []}
    try:
        proc = subprocess.run(
            [squeue, "--me", "-h", "-o", "%i|%j|%P|%T|%M|%l|%N|%b"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0:
            return {"available": True, "jobs": []}
        jobs: list[dict[str, str]] = []
        for line in proc.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 7:
                jobs.append(
                    {
                        "job_id": parts[0].strip(),
                        "name": parts[1].strip(),
                        "partition": parts[2].strip(),
                        "state": parts[3].strip(),
                        "elapsed": parts[4].strip(),
                        "time_limit": parts[5].strip(),
                        "node": parts[6].strip(),
                        "tres": parts[7].strip() if len(parts) >= 8 else "",
                    }
                )
        return {"available": True, "jobs": jobs}
    except Exception:
        return {"available": True, "jobs": []}


def render_slurm_batch_script(
    *,
    job_name: str,
    partition: str,
    gpus: int,
    cpus: int,
    mem_gb: int,
    time_limit: str,
    command: str,
) -> str:
    """Render a Triton-compliant ``sbatch`` script without submitting or cancelling jobs.

    Args:
        job_name: Human-readable Slurm job name.
        partition: Target Slurm partition (for example ``gpu-h200-141g-short``).
        gpus: Non-negative GPU count.
        cpus: Positive CPU core count.
        mem_gb: Positive host memory limit in GiB.
        time_limit: Slurm walltime string (for example ``04:00:00``).
        command: Explicit command line executed inside the batch allocation.

    Returns:
        Valid bash ``sbatch`` script text.

    Raises:
        InvariantViolationError: If any field is empty, invalid, or contains newlines.
    """
    for label, val in (
        ("job_name", job_name),
        ("partition", partition),
        ("time_limit", time_limit),
        ("command", command),
    ):
        require(bool(val.strip()), f"{label} must be non-empty")
        require("\n" not in val and "\r" not in val, f"{label} must be single-line")
    require(gpus >= 0, "gpus must be non-negative", context={"gpus": gpus})
    require_positive(float(cpus), "cpus")
    require_positive(float(mem_gb), "mem_gb")

    gpu_line = f"#SBATCH --gpus={gpus}\n" if gpus > 0 else ""
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"#SBATCH --job-name={job_name.strip()}\n"
        f"#SBATCH --partition={partition.strip()}\n"
        f"{gpu_line}"
        f"#SBATCH --cpus-per-task={cpus}\n"
        f"#SBATCH --mem={mem_gb}G\n"
        f"#SBATCH --time={time_limit.strip()}\n"
        "\n"
        'echo "Host: $(hostname)  Start: $(date -u +%Y-%m-%dT%H:%M:%SZ)"\n'
        f"{command.strip()}\n"
    )
