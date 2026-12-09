r"""On-allocation probe for CPU items of RESOURCE-RUNTIME, EXECUTION-DAG, BATCHED-ENVIRONMENT and ARTIFACT-STORE.

Runs inside a Slurm CPU allocation through srun (RESOURCE-RUNTIME O1/O2/R2c/R8b; EXECUTION-DAG B2/B3;
BATCHED-ENVIRONMENT item 3; ARTIFACT-STORE item 6).

Read-only except for two temporary files on node-local storage, which the probe removes. It never calls
scancel and never edits Slurm state. Output: scheduler facts, cgroup memory, CPU affinity, node-local write
and read bandwidth, a stage-local-then-verify round trip, and the inventory read. No market values.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=16G --time=00:30:00 \\
        .venv-x86/bin/python planning/native_modernization/resource_runtime/allocation_probe.py \\
        --out planning/native_modernization/resource_runtime/allocation_probe.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROBE_MB = 512


def _sh(*args: str) -> str:
    try:
        return subprocess.run(
            list(args), capture_output=True, text=True, timeout=60, check=False
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as error:  # read-only probes; record the failure
        return f"error: {error}"


def _cgroup_memory() -> dict[str, object]:
    """Working set per decision 28: anon + active_file from memory.stat (memory.current is absent here)."""
    stat = Path("/sys/fs/cgroup/memory.stat")
    out: dict[str, object] = {}
    if stat.exists():
        values = {
            k: int(v)
            for k, v in (
                line.split() for line in stat.read_text().splitlines() if len(line.split()) == 2
            )
        }
        out["anon_mb"] = round(values.get("anon", 0) / 2**20, 1)
        out["active_file_mb"] = round(values.get("active_file", 0) / 2**20, 1)
        out["inactive_file_mb"] = round(values.get("inactive_file", 0) / 2**20, 1)
        out["working_set_mb"] = round(
            (values.get("anon", 0) + values.get("active_file", 0)) / 2**20, 1
        )
    return out


def _heartbeat(job_id: str, seconds: float, every: float) -> list[str]:
    """Read-only sacct heartbeat: the job state at each tick. No scancel, no Slurm edits."""
    states = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        states.append(
            _sh("sacct", "-j", job_id, "-X", "--format=State", "-n", "-P").splitlines()[:1]
        )
        time.sleep(every)
    return [s[0] if s else "" for s in states]


def _stage_real_parts(source: Path, root: Path) -> dict[str, object]:
    """Stage the reconciled quote parts to node-local storage, verify every file's sha256, then remove the stage."""
    import hashlib
    import shutil as _sh_mod

    files = sorted(source.glob("quotes_part_*.parquet"))
    stage = root / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    verified = 0
    total_bytes = 0
    for path in files:
        target = stage / path.name
        _sh_mod.copyfile(path, target)
        digest_src = hashlib.sha256(path.read_bytes()).hexdigest()
        digest_dst = hashlib.sha256(target.read_bytes()).hexdigest()
        total_bytes += target.stat().st_size
        verified += int(digest_src == digest_dst)
    return {
        "files": len(files),
        "verified": verified,
        "bytes": total_bytes,
        "all_verified": verified == len(files),
    }


def _local_disk(path: Path) -> dict[str, object]:
    path.mkdir(parents=True, exist_ok=True)
    blob = path / "probe.bin"
    payload = os.urandom(PROBE_MB * 2**20)
    start = time.perf_counter()
    with blob.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    write_seconds = time.perf_counter() - start
    start = time.perf_counter()
    with blob.open("rb") as handle:
        handle.read()
    read_seconds = time.perf_counter() - start
    blob.unlink()
    return {
        "path_kind": "node-local tmp"
        if str(path).startswith(("/tmp", "/local", "/dev/shm"))
        else "other",
        "probe_mb": PROBE_MB,
        "write_mb_per_s": round(PROBE_MB / write_seconds, 1),
        "read_mb_per_s": round(PROBE_MB / read_seconds, 1),
    }


def _stage_and_verify(root: Path) -> dict[str, object]:
    source = root / "source.bin"
    source.write_bytes(os.urandom(64 * 2**20))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    staged = root / "staged.bin"
    shutil.copyfile(source, staged)
    verified = hashlib.sha256(staged.read_bytes()).hexdigest() == digest
    return {"bytes": 64 * 2**20, "stage_then_verify_ok": verified}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from compute.slurm.inventory import read_inventory

    job_id = os.environ.get("SLURM_JOB_ID", "")
    scratch = Path(os.environ.get("TMPDIR") or "/tmp") / f"qrl_probe_{job_id or os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        inventory = read_inventory()
        inventory_summary = (
            dataclasses.asdict(inventory)
            if dataclasses.is_dataclass(inventory)
            else {"repr": repr(inventory)[:300]}
        )
        disk = _local_disk(scratch)
        stage = _stage_real_parts(
            REPO / "logs/agents/data_scientist_engineer/2026-12-03_data_schemas/tick_parts", scratch
        )
        heartbeat = _heartbeat(job_id, 60.0, 10.0) if job_id else []
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    document = {
        "ledger": "RESOURCE-RUNTIME O1/O2/R2c/R8b; EXECUTION-DAG B2/B3; BATCHED-ENVIRONMENT item 3; ARTIFACT-STORE item 6",
        "scope": "scheduler facts, memory, affinity, local-disk timings and a stage-verify round trip; no market values",
        "slurm_job_id": job_id,
        "sacct_read_only": _sh(
            "sacct", "-j", job_id, "--format=JobID,State,AllocCPUS,Elapsed,MaxRSS", "-n", "-P"
        )
        if job_id
        else "no job id",
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "proc_cgroup": Path("/proc/self/cgroup").read_text().strip()
        if Path("/proc/self/cgroup").exists()
        else None,
        "cgroup_memory": _cgroup_memory(),
        "node_local_disk": disk,
        "stage_then_verify": stage,
        "heartbeat_states": heartbeat,
        "inventory_read": json.loads(json.dumps(inventory_summary, default=str)),
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: document[k]
                for k in ("cpu_affinity_count", "node_local_disk", "stage_then_verify")
            },
            indent=1,
        )
    )
    return 0 if stage["stage_then_verify_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
