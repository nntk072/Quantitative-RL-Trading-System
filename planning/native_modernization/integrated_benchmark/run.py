"""INTEGRATED-BENCHMARK: compose the measured workloads into one frozen, reproducible report.

The composition runs the PERFORMANCE-BASELINE workloads and the LEARNER-OPTIMIZATION timings with one
frozen metadata block, then writes one JSON document. The 2M-transition end-to-end run is a declared
parameter; it is run only inside an allocation, and the document records the host it ran on so a
login-host smoke run cannot be mistaken for the timed result.

Usage (repository root):
    python planning/native_modernization/integrated_benchmark/run.py --transitions 2000000 --out run.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import socket
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]


def _load(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compose(transitions: int, reps: int, rows: int) -> dict[str, Any]:
    """Run the composed benchmark and return the document.

    Args:
        transitions: Transitions of the end-to-end workload (the plan's 2M for the timed run).
        reps: Repetitions per workload.
        rows: Input size for the array workloads.

    Returns:
        The document: frozen metadata, the host, the declared transitions and every workload record.
    """
    harness = _load(
        "performance_baseline_harness",
        "planning/native_modernization/performance_baseline/harness.py",
    )
    learner = _load(
        "learner_optimization_timing",
        "planning/native_modernization/learner_optimization/timing.py",
    )
    metadata = harness.frozen_metadata(None)
    workloads = [harness.measure(name, rows, reps) for name in sorted(harness.WORKLOADS)]
    learner_records = learner.time_update_steps(transitions=transitions, reps=max(1, min(reps, 5)))
    return {
        "metadata": metadata,
        "host": socket.gethostname(),
        "declared_transitions": transitions,
        "workloads": workloads,
        "learner": learner_records,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the composed document. Returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transitions", type=int, default=2_000_000)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    document = compose(args.transitions, args.reps, args.rows)
    args.out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
