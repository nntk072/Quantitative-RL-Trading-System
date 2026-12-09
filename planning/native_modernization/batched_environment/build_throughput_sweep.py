r"""Throughput, thread and soak sweep of qrl_native.BatchTradingEnvironment (BATCHED-ENVIRONMENT items 1, 2).

Uses the long seeded walk episode from tests/unit/native_environment/env_differential_cases.py (one entry, then
holds) so every timed step is an active row. Runs batch sizes 1, 8, 64, 512 across thread counts 1, 2, 4, 8 with
the benchmark diagnostics level, three repeats each, then a fixed-duration soak at 64 rows and 8 threads that
samples peak RSS over time. Output: timings, rates and memory only; no prices, rewards or observations.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=02:00:00 \\
        .venv-x86/bin/python planning/native_modernization/batched_environment/build_throughput_sweep.py \\
        --out planning/native_modernization/batched_environment/throughput_sweep.json --soak-seconds 900
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BATCH_SIZES = (1, 8, 64, 512)
THREADS = (1, 2, 4, 8)
REPEATS = 3
STEPS = 2000
EPISODE_BARS = 20000
LEVEL = "benchmark"


def _case() -> dict[str, Any]:
    from tests.unit.native_environment import env_differential_cases as cases

    return cases._walk_case("throughput_walk", cases._spec(), 7, EPISODE_BARS, None, 1)


def _make(binding: Any, case: dict[str, Any], rows: int, threads: int) -> Any:
    return binding.BatchTradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        rows,
        threads,
        case["session_ids"],
        LEVEL,
        case.get("day_ids"),
    )


def _run(binding: Any, case: dict[str, Any], rows: int, threads: int, steps: int) -> float:
    env = _make(binding, case, rows, threads)
    env.reset(list(range(rows)), [case["seed"] + index for index in range(rows)])
    hold = [0.0] * (4 * rows)
    active = [True] * rows
    start = time.perf_counter()
    for _ in range(steps):
        env.step(hold, active)
    elapsed = time.perf_counter() - start
    env.close()
    return elapsed


def _sweep(binding: Any, case: dict[str, Any]) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for rows in BATCH_SIZES:
        for threads in THREADS:
            times = [_run(binding, case, rows, threads, STEPS) for _ in range(REPEATS)]
            median = statistics.median(times)
            rows_out.append(
                {
                    "batch_size": rows,
                    "threads": threads,
                    "steps": STEPS,
                    "median_seconds": round(median, 4),
                    "env_steps_per_second": round(rows * STEPS / median, 1),
                    "repeats": REPEATS,
                }
            )
    return rows_out


def _current_rss_mb() -> float:
    """Current resident set from /proc (not the peak), in MiB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS not found")


def _soak(binding: Any, case: dict[str, Any], seconds: float) -> dict[str, Any]:
    env = _make(binding, case, 64, 8)
    env.reset(list(range(64)), [case["seed"] + index for index in range(64)])
    hold = [0.0] * (4 * 64)
    active = [True] * 64
    start = time.perf_counter()
    steps = 0
    samples: list[float] = []
    next_sample = start
    while time.perf_counter() - start < seconds:
        env.step(hold, active)
        steps += 1
        if time.perf_counter() >= next_sample:
            samples.append(_current_rss_mb())
            next_sample += 60.0
    env.close()
    return {
        "seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "steps": steps,
        "rss_mb_first_minute": round(samples[0], 1) if samples else None,
        "rss_mb_last": round(samples[-1], 1) if samples else None,
        "rss_growth_mb": round(samples[-1] - samples[0], 1) if len(samples) > 1 else 0.0,
        "rss_samples_mb": [round(s, 1) for s in samples],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--soak-seconds", type=float, default=900.0)
    parser.add_argument("--soak-only", action="store_true")
    args = parser.parse_args()

    import qrl_native  # type: ignore[import-untyped]

    case = _case()
    document: dict[str, Any] = {
        "ledger": "BATCHED-ENVIRONMENT throughput, thread and soak sweep (items 1, 2)",
        "scope": "timings, rates and memory only; synthetic walk episode; no market values",
        "episode_bars": EPISODE_BARS,
        "diagnostics_level": LEVEL,
        "sweep": [] if args.soak_only else _sweep(qrl_native, case),
        "soak": _soak(qrl_native, case, args.soak_seconds),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document["soak"] | {"sweep_points": len(document["sweep"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
