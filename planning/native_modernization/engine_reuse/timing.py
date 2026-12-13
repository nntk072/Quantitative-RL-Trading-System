"""Login-host smoke timings for the engine-reuse trial.

These numbers are not a benchmark. They are single-process, in-memory runs on the
120-bar fixture, repeated a few times, on a shared login host. They show the order
of magnitude of per-step overhead and the cost of building an engine. A
PERFORMANCE-BASELINE run on a named allocation must measure the stages with
dispersion (see ``engine_selection.md``).

Usage::

    python -m planning.native_modernization.engine_reuse.timing --engine minimal --reps 5 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from .fixture import load_bar_tape
from .spike import MAIN_CSV_SHA256, build_engine, scenarios
from .tape import load_tape

SCENARIO = "main_structured_119"


def _episode(engine: Any, actions: list[int]) -> tuple[float, int]:
    """Run one episode and return ``(seconds, decisions executed before truncation)``."""
    t0 = time.perf_counter()
    engine.reset()
    executed = 0
    for a in actions:
        rec = engine.step(a)
        executed += 1
        if rec.truncated:
            break
    return time.perf_counter() - t0, executed


def time_minimal_or_nautilus(name: str, reps: int, root: Path) -> dict[str, Any]:
    """Time episodes for the minimal or NautilusTrader contender.

    Args:
        name: ``minimal`` or ``nautilus``.
        reps: Repetitions. Each repetition builds a new engine.
        root: Repository root.

    Returns:
        Timing summary with per-step microseconds and dispersion.
    """
    sc = scenarios(root)[SCENARIO]
    tape = load_bar_tape(Path(sc.bars_csv), MAIN_CSV_SHA256)
    actions = load_tape(Path(sc.tape_json))
    episode_s: list[float] = []
    build_s: list[float] = []
    steps = 0
    for _ in range(reps):
        t0 = time.perf_counter()
        engine = build_engine(name, tape, sc.config)
        build_s.append(time.perf_counter() - t0)
        elapsed, steps = _episode(engine, actions)
        episode_s.append(elapsed)
        if hasattr(engine, "dispose"):
            engine.dispose()
    per_step_us = [1e6 * s / steps for s in episode_s]
    return {
        "engine": name,
        "scenario": SCENARIO,
        "reps": reps,
        "decisions_per_episode": steps,
        "episode_seconds": episode_s,
        "build_seconds": build_s,
        "us_per_decision_median": statistics.median(per_step_us),
        "us_per_decision_min": min(per_step_us),
        "us_per_decision_max": max(per_step_us),
    }


def time_minimal_batch(ns: list[int], reps: int, root: Path) -> list[dict[str, Any]]:
    """Time N minimal engines stepped in one process, one call per decision each.

    Args:
        ns: Batch sizes.
        reps: Repetitions per batch size.
        root: Repository root.

    Returns:
        One summary per batch size with microseconds per environment-decision.
    """
    sc = scenarios(root)[SCENARIO]
    tape = load_bar_tape(Path(sc.bars_csv), MAIN_CSV_SHA256)
    actions = load_tape(Path(sc.tape_json))
    out: list[dict[str, Any]] = []
    for n in ns:
        per_env: list[float] = []
        for _ in range(reps):
            engines = [build_engine("minimal", tape, sc.config) for _ in range(n)]
            t0 = time.perf_counter()
            for e in engines:
                e.reset()
            for a in actions:
                for e in engines:
                    e.step(a)
            elapsed = time.perf_counter() - t0
            per_env.append(1e6 * elapsed / (n * len(actions)))
        out.append(
            {
                "engine": "minimal",
                "batch_environments": n,
                "reps": reps,
                "us_per_environment_decision_median": statistics.median(per_env),
                "us_per_environment_decision_min": min(per_env),
                "us_per_environment_decision_max": max(per_env),
            }
        )
    return out


def time_existing(reps: int) -> dict[str, Any]:
    """Time the oracle TradingEnv episode.

    Args:
        reps: Repetitions. Each repetition builds a new environment and resets it.

    Returns:
        Timing summary for the 60-decision oracle episode.
    """
    from . import existing_backend as eb

    episode_s: list[float] = []
    build_s: list[float] = []
    steps = 0
    for _ in range(reps):
        t0 = time.perf_counter()
        env = eb.make_env()
        build_s.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        steps = 0
        for a in eb.ORACLE_ACTIONS:
            _obs, _r, done, truncated, _info = env.step(int(a))
            steps += 1
            if done or truncated:
                break
        episode_s.append(time.perf_counter() - t1)
    per_step_us = [1e6 * s / steps for s in episode_s]
    return {
        "engine": eb.ENGINE_NAME,
        "scenario": "oracle_trading_env_120",
        "reps": reps,
        "decisions_per_episode": steps,
        "episode_seconds": episode_s,
        "build_seconds": build_s,
        "us_per_decision_median": statistics.median(per_step_us),
        "us_per_decision_min": min(per_step_us),
        "us_per_decision_max": max(per_step_us),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="engine_reuse.timing")
    parser.add_argument(
        "--engine", choices=["minimal", "nautilus", "existing", "minimal_batch"], required=True
    )
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.engine == "existing":
        result: Any = time_existing(args.reps)
    elif args.engine == "minimal_batch":
        result = time_minimal_batch([1, 2, 4, 8, 16, 32], args.reps, root)
    else:
        result = time_minimal_or_nautilus(args.engine, args.reps, root)
    doc = {
        "schema_version": "engine-reuse-smoke-timing.v1",
        "kind": "login-host smoke timing, not a benchmark",
        "host": platform.node().split(".")[0],
        "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "result": result,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result if isinstance(result, dict) else result[0], indent=1)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
