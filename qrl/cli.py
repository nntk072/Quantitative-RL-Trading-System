"""Single ``qrl`` entry point over every repository command surface.

Each surface keeps its own argument parser. ``qrl`` matches the longest registered
command path and forwards the remaining arguments unchanged, so ``qrl train backtest``
and ``qrl-train backtest`` accept the same arguments.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]


class Command(NamedTuple):
    """One ``qrl`` command: its path, the ``module:callable`` it runs, and its help summary."""

    path: tuple[str, ...]
    target: str
    summary: str


COMMANDS: tuple[Command, ...] = (
    Command(("data",), "market_data.cli:main", "Prepare, discover, and cache market data."),
    Command(("train",), "training.cli:main", "Train, baseline, backtest, and VAE operations."),
    Command(("evaluate",), "evaluation.cli:main", "Reanalyze checkpoints."),
    Command(
        ("experiment",),
        "experiments.cli:main",
        "Variant catalog and experiment-run operations.",
    ),
    Command(
        ("compute",),
        "compute.cli:main",
        "Device, resource, Slurm capacity, and worker operations.",
    ),
    Command(
        ("study",),
        "research_tools.studies.study_cli:main",
        "Register, validate, plan, and audit studies.",
    ),
    Command(
        ("artifacts", "verify"),
        "research_tools.artifacts.evidence.verify_result_manifest:main",
        "Verify a research result manifest against its schema.",
    ),
    Command(
        ("artifacts", "final"),
        "research_tools.artifacts.audits.verify_final_research_outputs:main",
        "Verify final research outputs against a manifest and source commit.",
    ),
    Command(
        ("artifacts", "release"),
        "research_tools.artifacts.audits.build_research_release_bundle:main",
        "Build a research release bundle from a release root.",
    ),
    Command(
        ("plot",),
        "evaluation.reporting.order_chart_regeneration:main",
        "Regenerate order charts for a run directory.",
    ),
    Command(
        ("plot", "report"),
        "qrl.plot_report:main",
        "Regenerate the standard figures for a finished run directory.",
    ),
    Command(
        ("live", "demo"),
        "integrations.mt5.cli.single_symbol_demo:main",
        "Run the MT5 single-symbol demo loop.",
    ),
    Command(
        ("live", "multi"),
        "integrations.mt5.cli.multi_symbol_trading:main",
        "Run the MT5 multi-symbol trading loop.",
    ),
    Command(
        ("live", "rl"),
        "live_trading_rl:main",
        "Run the RL live trading loop (source checkout only).",
    ),
    Command(
        ("check",),
        "qrl.cli:run_gate",
        "Run a tools/check gate (source checkout only).",
    ),
    Command(
        ("docs", "check"),
        "tools.documentation.check_docs:main",
        "Check documentation links, guides, and contracts.",
    ),
    Command(
        ("docs", "public-api"),
        "tools.documentation.public_api:main",
        "Check or write the public API inventory.",
    ),
    Command(
        ("docs", "api-usage"),
        "tools.documentation.api_usage:main",
        "Check or write the generated API usage pages.",
    ),
    Command(
        ("doctor",),
        "qrl.doctor:main",
        "Check configuration, interpreter, packages, and data paths.",
    ),
    Command(
        ("config", "validate"),
        "qrl.config_validate:main",
        "Validate the default configuration, studies, profiles, and rules.",
    ),
    Command(
        ("studio",),
        "qrl.studio.server:main",
        "Launch the unified localhost QRL Studio web platform.",
    ),
)


def run_gate() -> None:
    """Run ``tools/check`` with the arguments that follow ``qrl check``.

    Raises:
        SystemExit: If ``tools/check`` is not a file under the repository root. The message says a source checkout is required.
        SystemExit: Always, after ``tools/check`` finishes, carrying its return code as the process exit status.
    """
    script = ROOT / "tools" / "check"
    if not script.is_file():
        raise SystemExit("qrl check needs a source checkout: tools/check was not found")
    completed = subprocess.run([str(script), *sys.argv[1:]], check=False)
    raise SystemExit(completed.returncode)


def _match(args: list[str]) -> tuple[Command, list[str]] | None:
    """Return the longest command whose path prefixes ``args`` and the forwarded remainder.

    Args:
        args: The raw arguments after ``qrl``.

    Returns:
        The matched command and the arguments it receives, or ``None`` when no command matches.
    """
    matches = [command for command in COMMANDS if tuple(args[: len(command.path)]) == command.path]
    if not matches:
        return None
    command = max(matches, key=lambda item: len(item.path))
    return command, args[len(command.path) :]


def _resolve(target: str) -> Callable[[], object]:
    """Import ``module:callable`` and return the callable.

    Args:
        target: The ``module:callable`` path registered for a command.

    Returns:
        The resolved callable, not yet invoked.
    """
    module_name, _, attribute = target.partition(":")
    resolved: Callable[[], object] = getattr(importlib.import_module(module_name), attribute)
    return resolved


def _help() -> str:
    """Return the command table printed by ``qrl --help``.

    Returns:
        The usage line, one row per registered command, and a pointer to per-command help.
    """
    width = max(len(" ".join(command.path)) for command in COMMANDS)
    rows = [f"  qrl {' '.join(c.path):<{width}}  {c.summary}" for c in COMMANDS]
    return "\n".join(
        [
            "usage: qrl <command> [args]",
            "",
            "commands:",
            *rows,
            "",
            "Run `qrl <command> --help` for that command's options.",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    """Dispatch ``qrl`` arguments to the matching command surface and return its exit status.

    Args:
        argv: The arguments after ``qrl``; ``None`` reads ``sys.argv[1:]``.

    Raises:
        SystemExit: Always, with status 0 for help, 2 for an unknown command or a missing
            optional dependency, or the command's own status.
    """
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in {"-h", "--help"}:
        print(_help())
        raise SystemExit(0)
    matched = _match(args)
    if matched is None:
        print(f"qrl: unknown command {' '.join(args[:2])!r}\n\n{_help()}", file=sys.stderr)
        raise SystemExit(2)
    command, rest = matched
    name = " ".join(command.path)
    original = sys.argv
    sys.argv = [f"qrl {name}", *rest]
    try:
        result = _resolve(command.target)()
    except ModuleNotFoundError as exc:
        print(
            f"qrl: '{name}' could not import '{exc.name}'. Install that package, "
            "or run the command from a source checkout.",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    finally:
        sys.argv = original
    if isinstance(result, int):
        raise SystemExit(result)


if __name__ == "__main__":
    main()
