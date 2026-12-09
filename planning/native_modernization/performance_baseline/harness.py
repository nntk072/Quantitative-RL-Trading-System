"""PERFORMANCE-BASELINE harness: frozen metadata, repeated timings, dispersion, machine-readable output.

Offline part of the plan item. It runs the named workloads on the current host and writes one JSON
document with the frozen run metadata, every repetition, and the summary statistics (p50, p95, p99,
mean, standard deviation and a 95% confidence half-width). Allocation runs (the GPU learner, the
full-window ingestion and the 2M end-to-end) use the same harness inside the operator's allocation.
Nothing here fabricates a baseline: a workload that fails aborts the run, and the output records only
what was measured on this host.

Usage (repository root):
    python planning/native_modernization/performance_baseline/harness.py --reps 20 --out run.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "qrl.performance_baseline.v1"
SEED = 20260101


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def frozen_metadata(config_path: Path | None) -> dict[str, Any]:
    """Return the run metadata that must be frozen with every measurement.

    Args:
        config_path: Effective configuration file, hashed into the record when given.

    Returns:
        A JSON-compatible mapping: interpreter, platform, library versions, CPU count, the git head,
        the seed, and the configuration digest.
    """
    return {
        "schema": SCHEMA,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "git_head": _git_head(),
        "seed": SEED,
        "config_sha256": _sha256(config_path) if config_path else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def summarize(samples: list[float]) -> dict[str, float]:
    """Return dispersion statistics for one workload.

    Args:
        samples: Elapsed seconds, one per repetition; at least one.

    Returns:
        p50, p95, p99, mean, standard deviation (sample) and a 95% normal-approximation half-width.

    Raises:
        ValueError: If no sample is given.
    """
    if not samples:
        raise ValueError("at least one sample is required")
    values = np.asarray(samples, dtype=float)
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(values.size) if values.size > 1 else 0.0
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "mean": float(values.mean()),
        "std": std,
        "ci95_half_width": half_width,
        "n": int(values.size),
    }


def _synthetic_series(rows: int) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(SEED)
    return np.cumsum(rng.standard_normal(rows)).astype(np.float64)


def _rolling_zscore(rows: int) -> Callable[[], None]:
    series = _synthetic_series(rows)
    window = 252

    def run() -> None:
        import pandas as pd

        frame = pd.Series(series)
        mean = frame.rolling(window, min_periods=2).mean()
        std = frame.rolling(window, min_periods=2).std()
        _ = ((frame - mean) / std).to_numpy()

    return run


def _buffer_copy(rows: int) -> Callable[[], None]:
    source = np.ones((rows, 64), dtype=np.float32)
    target = np.empty_like(source)

    def run() -> None:
        np.copyto(target, source)

    return run


def _rolling_polars(rows: int) -> Callable[[], None]:
    series = _synthetic_series(rows)

    def run() -> None:
        from features.kernels.polars_rolling import rolling_frame

        rolling_frame(series, window=252, min_periods=2)

    return run


WORKLOADS: dict[str, Callable[[int], Callable[[], None]]] = {
    "rolling_zscore_pandas": _rolling_zscore,
    "rolling_statistics_polars": _rolling_polars,
    "buffer_copy_numpy": _buffer_copy,
}


def measure(name: str, rows: int, reps: int) -> dict[str, Any]:
    """Run one workload ``reps`` times and return its samples and summary.

    Args:
        name: Key of :data:`WORKLOADS`.
        rows: Input size of the workload.
        reps: Repetitions; at least one.

    Returns:
        The workload record with every sample and the summary statistics.

    Raises:
        KeyError: If the workload name is unknown.
        ValueError: If ``reps`` is not positive.
    """
    if name not in WORKLOADS:
        raise KeyError(f"unknown workload {name!r}; choose from {sorted(WORKLOADS)}")
    if reps < 1:
        raise ValueError("reps must be at least 1")
    run = WORKLOADS[name](rows)
    run()  # one untimed warm-up, so import and allocation cost is not in the samples
    samples: list[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        run()
        samples.append(time.perf_counter() - start)
    return {
        "workload": name,
        "rows": rows,
        "samples_seconds": samples,
        "summary": summarize(samples),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the requested workloads and write the JSON document.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit status: 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload", action="append", choices=sorted(WORKLOADS))
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    names = args.workload or sorted(WORKLOADS)
    document = {
        "metadata": frozen_metadata(args.config),
        "workloads": [measure(name, args.rows, args.reps) for name in names],
    }
    args.out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
