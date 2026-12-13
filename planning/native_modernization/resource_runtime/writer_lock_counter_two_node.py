r"""Clock-free two-node writer-lock check (EXECUTION-DAG cross-host writer lock).

Each task (one per node) takes ``market_data.dataset_sql.writer_lock`` on a shared database path several times. Inside
the lock it reads a shared occupancy file: a value of 1 when it acquires the lock means another holder is still inside,
which is a mutual-exclusion violation. It then marks occupancy, holds briefly, and clears it. No wall-clock times are
compared, so clock skew cannot create or hide an overlap.

    srun --immediate=60 --partition=batch-skl --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=2 --mem=4G \\
        --time=00:10:00 .venv-x86/bin/python planning/native_modernization/resource_runtime/writer_lock_counter_two_node.py \\
        --work <shared dir>
    .venv-x86/bin/python planning/native_modernization/resource_runtime/writer_lock_counter_two_node.py --reduce <shared dir>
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

HOLDS_PER_TASK = 5
HOLD_SECONDS = 1.0


def _worker(work: Path) -> int:
    from market_data.dataset_sql import ReadModelBusyError, writer_lock

    work.mkdir(parents=True, exist_ok=True)
    db = work / "read_model.duckdb"
    occupancy = work / "occupancy.txt"
    events = work / "events.jsonl"
    occupancy.touch(exist_ok=True)
    task = int(os.environ.get("SLURM_PROCID", "0"))
    host = socket.gethostname()
    acquired = 0
    while acquired < HOLDS_PER_TASK:
        try:
            with writer_lock(db):
                seen = occupancy.read_text().strip() or "0"
                violated = seen != "0"
                occupancy.write_text("1")
                time.sleep(HOLD_SECONDS)
                occupancy.write_text("0")
                acquired += 1
                _append(
                    events, {"task": task, "host": host, "event": "hold", "violation": violated}
                )
        except ReadModelBusyError:
            _append(events, {"task": task, "host": host, "event": "refused"})
            time.sleep(0.05)
    return 0


def _append(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _reduce(work: Path, out: Path) -> int:
    records = [json.loads(line) for line in (work / "events.jsonl").read_text().splitlines()]
    holds = [r for r in records if r["event"] == "hold"]
    document = {
        "ledger": "EXECUTION-DAG cross-host writer lock (clock-free occupancy check)",
        "scope": "occupancy violations and counts only; no wall-clock comparison",
        "hosts": sorted({r["host"] for r in records}),
        "holds": len(holds),
        "expected_holds": HOLDS_PER_TASK * len({r["task"] for r in records}),
        "refusals": sum(1 for r in records if r["event"] == "refused"),
        "occupancy_violations": sum(1 for r in holds if r["violation"]),
        "mutual_exclusion_held": (
            sum(1 for r in holds if r["violation"]) == 0
            and len(holds) == HOLDS_PER_TASK * len({r["task"] for r in records})
        ),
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
        return _reduce(args.reduce, args.out or args.reduce / "writer_lock_counter_two_node.json")
    if args.work is None:
        parser.error("--work is required for a worker run")
    return _worker(args.work)


if __name__ == "__main__":
    raise SystemExit(main())
