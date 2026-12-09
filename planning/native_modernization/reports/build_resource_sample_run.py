r"""Real resource-sample measurement published through the registry producer (RESULT-REGISTRY resource samples).

Inside a Slurm CPU allocation, runs the native batch environment for a fixed time and samples the process
every few seconds (CPU seconds, peak RSS). The samples are published with ``record_resource_samples`` into a
temporary registry under a fixture run identity, because the registry test fixture is the only declared run.
Counts and measured values only; no market data is written.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=16G --time=00:15:00 \\
        .venv-x86/bin/python planning/native_modernization/reports/build_resource_sample_run.py \\
        --root logs/agents/evidence_reporting_engineer/2026-12-03_resource/registry \\
        --out planning/native_modernization/reports/resource_sample_run.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DURATION_SECONDS = 60.0
SAMPLE_EVERY_SECONDS = 5.0
ROWS = 64
THREADS = 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import qrl_native  # type: ignore[import-untyped]
    from tests.unit.experiments import result_registry_support as support
    from tests.unit.native_environment import env_differential_cases as cases

    from artifacts.blobs import BlobStore
    from experiments.registry.projection import open_registry, rebuild_registry
    from experiments.registry.records import RegistryLayout
    from experiments.registry.resource_completion import ResourceSample, record_resource_samples
    from experiments.registry.run_completion import record_run_completion

    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    identity = variant.run_identity(1)

    if args.root.exists():
        shutil.rmtree(args.root)
    layout = RegistryLayout(args.root)
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )

    case = cases._walk_case("resource_walk", cases._spec(), 7, 20000, None, 1)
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

    samples: list[ResourceSample] = []
    start = time.monotonic()
    next_sample = start
    steps = 0
    while time.monotonic() - start < DURATION_SECONDS:
        env.step(hold, active)
        steps += 1
        now = time.monotonic()
        if now >= next_sample:
            samples.append(
                ResourceSample(
                    sample_index=len(samples),
                    sampled_at=dt.datetime.now(dt.UTC).isoformat(),
                    cpu_seconds=round(time.process_time(), 3),
                    peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
                    gpu_memory_bytes=None,
                )
            )
            next_sample += SAMPLE_EVERY_SECONDS
    env.close()

    publication = record_resource_samples(
        layout.root, identity=identity, attempt_number=1, samples=samples
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        row = con.execute("SELECT count(*) FROM resource_samples").fetchone()
        assert row is not None
        stored = row[0]
    finally:
        con.close()

    document = {
        "ledger": "RESULT-REGISTRY resource samples (real measurement inside an allocation)",
        "scope": "one 60 s measurement of the native batch environment; fixture run identity",
        "duration_seconds": DURATION_SECONDS,
        "sample_every_seconds": SAMPLE_EVERY_SECONDS,
        "rows": ROWS,
        "threads": THREADS,
        "steps": steps,
        "samples_recorded": len(samples),
        "samples_in_registry": int(stored),
        "final_cpu_seconds": samples[-1].cpu_seconds if samples else None,
        "final_peak_rss_mb": round((samples[-1].peak_rss_bytes or 0) / 2**20, 1)
        if samples
        else None,
        "publication": str(getattr(publication, "__dict__", publication))[:300],
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if stored == len(samples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
