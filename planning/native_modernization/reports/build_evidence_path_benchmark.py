r"""Evidence-path benchmark of the v1 ledger sidecar (EVALUATION-ENGINE item 11).

Writes N synthetic episodes with ``write_v1_tables`` (digest-verified, write-once), reads each back with
``read_v1_tables`` and checks the round trip, at three sizes. Output carries counts and timings only.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=16G --time=01:00:00 \\
        .venv-x86/bin/python planning/native_modernization/reports/build_evidence_path_benchmark.py \\
        --root logs/agents/evidence_reporting_engineer/2026-12-03_evidence/bench \\
        --out planning/native_modernization/reports/evidence_path_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SIZES = (100, 1000, 5000)


def _episode(index: int) -> Any:
    from evaluation.ledger.v1_tables import DecisionRow, EpisodeTables, FillRow, OrderRow

    episode = f"ep{index}"
    return EpisodeTables(
        decisions=(DecisionRow(f"d{index}", episode, 0, "1"),),
        orders=(OrderRow(f"o{index}", f"d{index}", "BUY", 2.0),),
        fills=(FillRow(f"p{index}", f"o{index}", 2.0, 100.0),),
        risk=(),
        exits=(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from evaluation.ledger.v1_store import read_v1_tables, write_v1_tables

    results = []
    for size in SIZES:
        root = args.root / f"n{size}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        write_start = time.perf_counter()
        for index in range(size):
            (root / f"ep{index}").mkdir(parents=True)
            write_v1_tables(root / f"ep{index}", _episode(index))
        write_seconds = time.perf_counter() - write_start
        read_start = time.perf_counter()
        matches = 0
        for index in range(size):
            if read_v1_tables(root / f"ep{index}") == _episode(index):
                matches += 1
        read_seconds = time.perf_counter() - read_start
        results.append(
            {
                "episodes": size,
                "write_ms_per_episode": round(1000 * write_seconds / size, 3),
                "read_ms_per_episode": round(1000 * read_seconds / size, 3),
                "round_trip_matches": matches,
                "round_trip_all_equal": matches == size,
            }
        )
        shutil.rmtree(root)

    document = {
        "ledger": "EVALUATION-ENGINE item 11 (evidence-path benchmark)",
        "scope": "synthetic one-fill episodes; timings and round-trip counts only",
        "sizes": results,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if all(r["round_trip_all_equal"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
