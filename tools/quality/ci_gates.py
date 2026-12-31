#!/usr/bin/env python3
"""Run the required CI gates on this machine, in CI order, and keep going after a failure.

Each gate calls the same ``./tools/check`` target as its hosted job, so a red hosted job
is reproduced with ``./tools/check ci-local --only <gate>``. Hosted-only behaviour is not
mirrored: the ``unit`` and ``ci-success`` aggregators (the summary here replaces them) and
``advisory / coverage``, which is advisory and not required.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_ROOT = ROOT / "logs" / "ci-local"
CI_ACTION = ROOT / ".github" / "actions" / "qrl-environment" / "action.yml"
UV_FALLBACK = Path.home() / ".local" / "bin" / "uv"


@dataclass(frozen=True)
class Gate:
    """One required CI gate: the hosted job it mirrors and the ``tools/check`` call it makes."""

    name: str
    job: str
    target: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    #: Gate names that must finish, pass or fail, before this gate starts.
    #: Unselected names are ignored.
    after: tuple[str, ...] = ()
    #: Runs alone, so nothing else starts while it runs.
    #: Used for gates that write shared build trees.
    exclusive: bool = False


@dataclass(frozen=True)
class GateResult:
    """Outcome of one gate subprocess: its exit status, wall-clock seconds, and log file."""

    gate: Gate
    returncode: int
    seconds: float
    log: Path

    @property
    def passed(self) -> bool:
        """Whether the gate exited with status 0.

        Returns:
            ``True`` when ``returncode`` is 0, otherwise ``False``.
        """
        return self.returncode == 0


def _unit_shard(shard: str, paths: str) -> Gate:
    """Build the gate that runs one unit shard with its own coverage part."""
    return Gate(
        name=f"unit-shard:{shard}",
        job="unit",
        target="unit-shard",
        args=tuple(paths.split()),
        env=(("QRL_COVERAGE_FILE", f".coverage.unit.{shard}"),),
    )


# These jobs require hosted platform matrices, a disposable database service,
# or installed browser engines and system dependencies.
HOSTED_ONLY_JOBS = frozenset(
    {"studio-windows", "python-compatibility", "postgres-integration", "studio-browser-engines"}
)

# Same order as the ``needs`` chain in .github/workflows/ci.yml.
REQUIRED_GATES: tuple[Gate, ...] = (
    Gate("dependency-lock", "dependency-lock", "deps"),
    Gate("language-quality", "language-quality", "language-quality"),
    Gate("security-deps", "security-deps", "security-deps"),
    Gate("security-secrets", "security-secrets", "security-secrets"),
    Gate("quality", "quality", "quality"),
    Gate("architecture", "architecture", "architecture"),
    Gate("docs-checks", "docs", "docs-checks"),
    Gate("docs-build", "docs", "docs-build", exclusive=True),
    Gate("graph-quality", "graph-quality", "graph-quality"),
    Gate("contracts", "contracts", "contracts"),
    Gate("rust-quality", "rust-quality", "rust-quality"),
    _unit_shard("evaluation", "tests/unit/evaluation tests/unit/native_modernization"),
    _unit_shard("simulation-config", "tests/unit/simulation tests/unit/configuration"),
    _unit_shard(
        "features-and-contracts",
        "tests/unit/features tests/unit/decisioning tests/unit/artifacts "
        "tests/unit/research_tools tests/unit/tooling tests/unit/qrl",
    ),
    _unit_shard("training-data", "tests/unit/training tests/unit/market_data tests/unit/research"),
    _unit_shard(
        "trading-and-experiments",
        "tests/unit/trading tests/unit/experiments tests/unit/live tests/unit/native_environment",
    ),
    _unit_shard(
        "compute-and-models",
        "tests/unit/models tests/unit/compute tests/unit/integrations tests/unit/learning",
    ),
    Gate("build-smoke", "build-smoke", "build", exclusive=True),
    Gate(
        "integration",
        "integration",
        "integration",
        env=(("QRL_COVERAGE_FILE", ".coverage.integration"),),
    ),
    Gate("parity", "parity", "parity"),
    Gate("training-smoke", "training-smoke", "training-smoke"),
    Gate("studio-frontend", "studio-frontend", "studio-frontend", exclusive=True),
    Gate("studio-models", "studio-models", "studio-models"),
    Gate("studio-browser", "studio-browser", "studio-browser", exclusive=True),
    Gate("studio-container", "studio-container", "studio-container", exclusive=True),
    Gate("rithmic-offline", "rithmic-offline", "rithmic-offline"),
    Gate(
        "coverage-report",
        "coverage-report",
        "coverage-report",
        env=(("QRL_COVERAGE_DATA_DIR", "."),),
        after=(
            "unit-shard:evaluation",
            "unit-shard:simulation-config",
            "unit-shard:features-and-contracts",
            "unit-shard:training-data",
            "unit-shard:trading-and-experiments",
            "unit-shard:compute-and-models",
            "integration",
        ),
    ),
)


def gate_by_name(name: str) -> Gate:
    """Return the required gate with this name.

    Args:
        name: Gate name as printed by ``--list``.

    Returns:
        The matching entry of ``REQUIRED_GATES``.

    Raises:
        KeyError: If no required gate has this name. The message lists the known names.
    """
    for gate in REQUIRED_GATES:
        if gate.name == name:
            return gate
    known = ", ".join(gate.name for gate in REQUIRED_GATES)
    raise KeyError(f"unknown gate {name!r}; known gates: {known}")


def pinned_uv_version(action: Path = CI_ACTION) -> str:
    """Return the uv version that CI installs through ``astral-sh/setup-uv``.

    Args:
        action: Composite action file whose ``astral-sh/setup-uv`` step pins ``version``.

    Returns:
        The quoted ``version`` value of that step.

    Raises:
        OSError: If ``action`` cannot be read.
        RuntimeError: If no ``astral-sh/setup-uv`` step with a quoted version is found.
    """
    text = action.read_text(encoding="utf-8")
    match = re.search(r'astral-sh/setup-uv@v\d+.*?version:\s*"([^"]+)"', text, re.DOTALL)
    if match is None:
        raise RuntimeError(f"no uv version is pinned in {action}")
    return match.group(1)


def uv_version(binary: str) -> str | None:
    """Return the version that ``binary --version`` prints, or None when it cannot run.

    Args:
        binary: Executable name or path to run with ``--version``.

    Returns:
        The second whitespace-separated word of the command's standard output, usually the
        version string. ``None`` when the command cannot be started, exits with a non-zero
        status, or prints fewer than two words.
    """
    try:
        completed = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    words = completed.stdout.split()
    return words[1] if len(words) > 1 else None


def resolve_uv(pinned: str, explicit: str | None) -> str:
    """Return the uv that matches the CI pin; a mismatched ``QRL_UV`` is an error, not a fallback.

    Hosted CI runs uv 0.12.17. A newer local uv writes environment markers differently, so
    ``deps-check`` fails here while passing in CI.

    Args:
        pinned: uv version that CI installs, as returned by ``pinned_uv_version``.
        explicit: Path from ``QRL_UV``, or ``None``/empty to search the default locations.

    Returns:
        The ``explicit`` path when it reports ``pinned``, otherwise ``"uv"`` or the
        fallback install path when either reports ``pinned``.

    Raises:
        RuntimeError: If ``explicit`` reports a different version, or if no candidate
            reports ``pinned``.
    """
    if explicit:
        found = uv_version(explicit)
        if found != pinned:
            raise RuntimeError(f"QRL_UV={explicit} is uv {found}; CI pins uv {pinned}")
        return explicit
    for candidate in ("uv", str(UV_FALLBACK)):
        if uv_version(candidate) == pinned:
            return candidate
    raise RuntimeError(
        f"CI pins uv {pinned}; no uv on PATH or at {UV_FALLBACK} matches. "
        f"Set QRL_UV to a uv {pinned} binary."
    )


def _run_one(gate: Gate, *, root: Path, log_dir: Path, base_env: Mapping[str, str]) -> GateResult:
    """Run one gate through ``tools/check``, writing its output to the gate's own log."""
    log = log_dir / f"{gate.name.replace(':', '-')}.log"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            [str(root / "tools" / "check"), gate.target, *gate.args],
            cwd=root,
            env={**base_env, **dict(gate.env)},
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return GateResult(gate, completed.returncode, time.monotonic() - started, log)


def run_gates(
    gates: Sequence[Gate],
    *,
    root: Path = ROOT,
    log_dir: Path,
    environ: Mapping[str, str] | None = None,
    jobs: int = 1,
) -> list[GateResult]:
    """Run the gates as concurrent subprocesses, at most ``jobs`` at once, and never stop early.

    A gate starts once every gate named in its ``after`` tuple has finished, pass or fail.
    An ``exclusive`` gate starts only when nothing else is running, and nothing starts while
    it runs. With ``jobs=1`` the gates run one at a time in the order given.

    Args:
        gates: Gates to run. Results are returned in this order.
        root: Repository root; each gate runs ``root / "tools" / "check"`` from here.
        log_dir: Directory for per-gate logs, created if missing. Each gate writes
            ``<name with ':' replaced by '-'>.log`` into it.
        environ: Base environment for the subprocesses. ``None`` copies ``os.environ``.
            ``QRL_PYTHON`` and ``QRL_CHECK_NO_SYNC`` are set here only when absent.
        jobs: Maximum number of gates running at once.

    Returns:
        One ``GateResult`` per input gate, in input order.

    Raises:
        ValueError: If ``jobs`` is less than 1.
        RuntimeError: If no gate is running and the remaining gates cannot start, for
            example because an ``after`` dependency is never satisfied.
    """
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    log_dir.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ if environ is None else environ)
    base_env.setdefault("QRL_PYTHON", sys.executable)
    base_env.setdefault("QRL_CHECK_NO_SYNC", "1")
    selected = {gate.name for gate in gates}
    waiting = list(gates)
    running: dict[Future[GateResult], Gate] = {}
    finished: dict[str, GateResult] = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while waiting or running:
            for gate in list(waiting):
                if len(running) >= jobs or any(other.exclusive for other in running.values()):
                    break
                if any(name in selected and name not in finished for name in gate.after):
                    continue
                if gate.exclusive and running:
                    continue
                waiting.remove(gate)
                future = pool.submit(_run_one, gate, root=root, log_dir=log_dir, base_env=base_env)
                running[future] = gate
            if not running:
                raise RuntimeError(f"gates cannot start: {[gate.name for gate in waiting]}")
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                finished[result.gate.name] = result
                status = "PASS" if result.passed else f"FAIL({result.returncode})"
                print(
                    f"{status} {result.gate.name} ({result.seconds:.0f}s) log: {result.log}",
                    flush=True,
                )
                del running[future]
    return [finished[gate.name] for gate in gates]


def format_summary(results: Sequence[GateResult]) -> str:
    """Render one PASS/FAIL line per gate followed by the pass count.

    Args:
        results: Gate results in the order they should be displayed.

    Returns:
        Multi-line text with one ``PASS`` or ``FAIL`` line per result, giving the gate name
        and its log path, followed by a line such as ``"3 of 4 gates passed"``.
    """
    lines = [f"{'PASS' if r.passed else 'FAIL'}  {r.gate.name}  {r.log}" for r in results]
    passed = sum(1 for r in results if r.passed)
    lines.append(f"{passed} of {len(results)} gates passed")
    return "\n".join(lines)


def _clear_stale_coverage(root: Path) -> None:
    """Delete coverage parts left by an earlier run so the report combines only fresh data.

    Gates write ``.coverage.*`` parts, and ``coverage-report`` combines every part it finds,
    so a stale part from an earlier run would otherwise be merged into the report.
    """
    for stale in [root / ".coverage", *root.glob(".coverage.*")]:
        if stale.is_file():
            stale.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: list gates, or run the selected gates and return 0 only if all pass.

    Args:
        argv: Argument list without the program name, or ``None`` to read ``sys.argv``.

    Returns:
        ``0`` after ``--list`` or when every selected gate passes; ``1`` when any gate
        fails; ``2`` for an unknown ``--only`` name or when uv cannot be resolved.
        A summary is written to ``summary.txt`` in the log directory.

    Raises:
        SystemExit: If argument parsing fails, including ``--jobs`` below 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print gate names and exit")
    parser.add_argument(
        "--only",
        metavar="NAME[,NAME...]",
        help="run only these gates (names from --list); keeps the coverage parts of other gates",
    )
    parser.add_argument("--log-dir", type=Path, help="directory for per-gate logs")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="run up to N gates at once as concurrent subprocesses (default 1: one at a time)",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    if args.list:
        for gate in REQUIRED_GATES:
            print(f"{gate.name}\t{gate.job}\t./tools/check {gate.target} {' '.join(gate.args)}")
        return 0

    if args.only:
        try:
            gates = [gate_by_name(name.strip()) for name in args.only.split(",") if name.strip()]
        except KeyError as error:
            print(error.args[0], file=sys.stderr)
            return 2
    else:
        gates = list(REQUIRED_GATES)

    try:
        uv = resolve_uv(pinned_uv_version(), os.environ.get("QRL_UV") or None)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2
    if not args.only:
        _clear_stale_coverage(ROOT)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir = args.log_dir or DEFAULT_LOG_ROOT / stamp
    results = run_gates(
        gates, log_dir=log_dir, environ={**os.environ, "QRL_UV": uv}, jobs=args.jobs
    )
    summary = format_summary(results)
    (log_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
