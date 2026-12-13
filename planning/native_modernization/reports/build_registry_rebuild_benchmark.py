r"""Rebuild-cost benchmark of the result registry (RESULT-REGISTRY item 7).

Creates N synthetic completed attempts of the declared run identity with the test support fixtures, then times
``rebuild_registry`` three times at each size. Output carries counts and timings only.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=01:00:00 \\
        .venv-x86/bin/python planning/native_modernization/reports/build_registry_rebuild_benchmark.py \\
        --root logs/agents/evidence_reporting_engineer/2026-12-03_registry/bench \\
        --out planning/native_modernization/reports/registry_rebuild_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SIZES = (50, 200, 500)
REPEATS = 3


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from tests.unit.experiments import result_registry_support as support

    from artifacts.blobs import BlobStore
    from experiments.registry.projection import rebuild_registry
    from experiments.registry.records import RegistryLayout
    from experiments.registry.run_completion import record_run_completion

    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    results = []
    for size in SIZES:
        root = args.root / f"n{size}"
        if root.exists():
            shutil.rmtree(root)
        layout = RegistryLayout(root / "registry")
        blobs = BlobStore(layout.blobs)
        identity = variant.run_identity(1)
        for attempt in range(1, size + 1):
            record_run_completion(
                layout.root,
                effective=variant,
                identity=identity,
                attempt_number=attempt,
                engineering_status="succeeded",
                config_bytes=b"{}",
            )
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            rebuild_registry(layout, blobs)
            times.append(time.perf_counter() - start)
        results.append(
            {
                "runs": size,
                "median_seconds": round(statistics.median(times), 4),
                "seconds_per_run_ms": round(1000 * statistics.median(times) / size, 3),
                "repeats": REPEATS,
            }
        )
        shutil.rmtree(root)

    document = {
        "ledger": "RESULT-REGISTRY item 7 (rebuild cost)",
        "scope": "synthetic fixture runs; timings only; not scientific evidence",
        "sizes": results,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
