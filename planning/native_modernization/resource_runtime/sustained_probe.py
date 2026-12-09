r"""Sustained single-job probe (RESOURCE-RUNTIME per-task working set; EXECUTION-DAG B2/B3; ARTIFACT-STORE item 6).

One long Slurm CPU allocation, one process, about an hour. The native batch environment runs continuously (64 rows,
2 threads). Every minute the probe records, from inside the task: the per-task cgroup memory (through
compute.slurm.inventory.read_inventory), the process resident set, and a read-only sacct state for the job. Only
sacct reads and the probe's own files are touched; nothing calls scancel or edits Slurm. Three times during the run it
stages the reconciled quote parts (1.21 GB) to node-local storage and verifies every file's sha256 before removing the
stage. Output: time series and counts only; no market values.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=01:30:00 -J qrl-sustained-probe \\
        .venv-x86/bin/python planning/native_modernization/resource_runtime/sustained_probe.py \\
        --minutes 60 --parts logs/agents/data_scientist_engineer/2026-12-03_data_schemas/tick_parts \\
        --out planning/native_modernization/resource_runtime/sustained_probe.json
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ROWS = 64
THREADS = 2
STAGE_FRACTIONS = (0.25, 0.5, 0.75)  # stage points as fractions of --minutes


def _rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return -1.0


def _sacct_state(job_id: str) -> str:
    if not job_id:
        return "no job id"
    out = subprocess.run(
        ["sacct", "-j", job_id, "-X", "--format=State", "-n", "-P"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    ).stdout.strip()
    return out.splitlines()[0] if out else "unknown"


def _stage_and_verify(source: Path, scratch: Path) -> dict[str, object]:
    stage = scratch / f"stage_{int(time.time())}"
    stage.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob("quotes_part_*.parquet"))
    verified = 0
    total = 0
    start = time.perf_counter()
    for path in files:
        target = stage / path.name
        shutil.copyfile(path, target)
        total += target.stat().st_size
        verified += int(
            hashlib.sha256(path.read_bytes()).digest()
            == hashlib.sha256(target.read_bytes()).digest()
        )
    shutil.rmtree(stage, ignore_errors=True)
    return {
        "files": len(files),
        "verified": verified,
        "bytes": total,
        "seconds": round(time.perf_counter() - start, 2),
        "all_verified": verified == len(files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import qrl_native  # type: ignore[import-untyped]
    from tests.unit.native_environment import env_differential_cases as cases

    from compute.slurm.inventory import read_inventory

    job_id = os.environ.get("SLURM_JOB_ID", "")
    scratch = Path(os.environ.get("TMPDIR") or "/tmp") / f"qrl_sustained_{job_id or os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)

    case = cases._walk_case("sustained_walk", cases._spec(), 7, 20000, None, 1)
    env = qrl_native.BatchTradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        ROWS,
        THREADS,
        case["session_ids"],
        "benchmark",
        case.get("day_ids"),
    )
    env.reset(list(range(ROWS)), [case["seed"] + i for i in range(ROWS)])
    hold = [0.0] * (4 * ROWS)
    active = [True] * ROWS

    series: list[dict[str, object]] = []
    stages: list[dict[str, object]] = []
    start = time.monotonic()
    total_seconds = args.minutes * 60.0
    next_sample = start
    steps = 0
    stage_points = [args.minutes * f for f in STAGE_FRACTIONS]
    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= total_seconds:
                break
            env.step(hold, active)
            steps += 1
            if time.monotonic() >= next_sample:
                inventory = read_inventory()
                inv = dataclasses.asdict(inventory)
                series.append(
                    {
                        "minute": round(elapsed / 60.0, 2),
                        "sampled_at": dt.datetime.now(dt.UTC).isoformat(),
                        "task_memory_current_mb": round(inv["memory_current_bytes"] / 2**20, 1),
                        "task_memory_peak_mb": round(inv["memory_peak_bytes"] / 2**20, 1),
                        "process_rss_mb": round(_rss_mb(), 1),
                        "slurm_state": _sacct_state(job_id),
                        "steps_so_far": steps,
                    }
                )
                while stage_points and elapsed / 60.0 >= stage_points[0]:
                    point = stage_points.pop(0)
                    stages.append(
                        {"at_minute": round(point, 1), **_stage_and_verify(args.parts, scratch)}
                    )
                next_sample = time.monotonic() + 60.0
    finally:
        env.close()
        shutil.rmtree(scratch, ignore_errors=True)

    states = [str(row["slurm_state"]) for row in series]
    document = {
        "ledger": "RESOURCE-RUNTIME per-task working set; EXECUTION-DAG B2/B3 sustained probe; ARTIFACT-STORE item 6",
        "scope": "counts, memory, state and timing series; no market values",
        "slurm_job_id": job_id,
        "minutes_requested": args.minutes,
        "minutes_run": round((time.monotonic() - start) / 60.0, 2),
        "steps": steps,
        "rows": ROWS,
        "threads": THREADS,
        "series": series,
        "stage_then_verify_runs": stages,
        "stages_all_verified": all(s["all_verified"] for s in stages) if stages else False,
        "slurm_states_observed": sorted(set(states)),
        "peak_rss_mb_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: document[k]
                for k in ("minutes_run", "steps", "stages_all_verified", "slurm_states_observed")
            },
            indent=1,
        )
    )
    return 0 if document["stages_all_verified"] and len(series) >= args.minutes - 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
