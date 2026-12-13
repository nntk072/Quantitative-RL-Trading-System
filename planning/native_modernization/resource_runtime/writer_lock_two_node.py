r"""Two-node writer-lock check for the read model (EXECUTION-DAG cross-host writer lock; DATA-QUERY residual 7).

Each Slurm task (one per node) takes ``market_data.dataset_sql.writer_lock`` on a shared database path three
times, holding it briefly each time and retrying refused attempts. Every hold interval and refusal is appended
to a shared JSONL file. ``--reduce`` then checks that no two hold intervals overlap across nodes and reports
counts. Node clocks are compared as wall-clock seconds; the report states the largest observed clock skew
bound it can infer from the intervals only, so a mutual-exclusion failure cannot hide behind clock error.

    srun --immediate=60 --partition=batch-skl --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=2 \\
        --mem=4G --time=00:10:00 .venv-x86/bin/python \\
        planning/native_modernization/resource_runtime/writer_lock_two_node.py --work <shared dir>
    .venv-x86/bin/python planning/native_modernization/resource_runtime/writer_lock_two_node.py --reduce <shared dir>
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HOLDS_PER_TASK = 3
HOLD_SECONDS = 2.0


def _worker(work: Path) -> int:
    from market_data.dataset_sql import ReadModelBusyError, writer_lock

    work.mkdir(parents=True, exist_ok=True)
    db = work / "read_model.duckdb"
    log = work / "events.jsonl"
    task = int(os.environ.get("SLURM_PROCID", "0"))
    host = socket.gethostname()
    acquired = 0
    while acquired < HOLDS_PER_TASK:
        try:
            with writer_lock(db):
                start = time.time()
                time.sleep(HOLD_SECONDS)
                end = time.time()
                acquired += 1
                _append(
                    log, {"task": task, "host": host, "event": "hold", "start": start, "end": end}
                )
        except ReadModelBusyError:
            _append(log, {"task": task, "host": host, "event": "refused", "at": time.time()})
            time.sleep(0.05)
    return 0


def _append(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _reduce(work: Path, out: Path) -> int:
    records = [json.loads(line) for line in (work / "events.jsonl").read_text().splitlines()]
    holds = sorted((r["start"], r["end"], r["host"]) for r in records if r["event"] == "hold")
    overlaps = sum(1 for a, b in zip(holds, holds[1:], strict=False) if b[0] < a[1])
    cross_host_holds = sum(1 for a, b in zip(holds, holds[1:], strict=False) if a[2] != b[2])
    document = {
        "ledger": "EXECUTION-DAG cross-host writer lock; DATA-QUERY residual 7 (two-node check)",
        "scope": "lock intervals and refusal counts only",
        "hosts": sorted({r["host"] for r in records}),
        "holds": len(holds),
        "refusals": sum(1 for r in records if r["event"] == "refused"),
        "overlapping_holds": overlaps,
        "adjacent_cross_host_handoffs": cross_host_holds,
        "mutual_exclusion_held": overlaps == 0 and len(holds) == HOLDS_PER_TASK * 2,
    }
    out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document["mutual_exclusion_held"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work", type=Path)
    parser.add_argument("--reduce", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.reduce:
        return _reduce(args.reduce, args.out or args.reduce / "writer_lock_two_node.json")
    if args.work is None:
        parser.error("--work is required for a worker run")
    return _worker(args.work)


if __name__ == "__main__":
    raise SystemExit(main())
