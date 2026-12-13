"""Stable compute and Slurm command surface."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path


def _forward(callable_main: Callable[[], object], argv: list[str]) -> None:
    """Run a command entry point with ``sys.argv`` temporarily replaced by ``argv``.

    ``sys.argv`` is restored afterwards. A nonzero integer result is raised as ``SystemExit``.

    Args:
        callable_main: Argument-free entry point that reads ``sys.argv``.
        argv: Arguments placed after the program name in ``sys.argv``.

    Raises:
        SystemExit: If ``callable_main`` returns a nonzero integer.
    """
    original = sys.argv
    try:
        sys.argv = [original[0], *argv]
        result = callable_main()
        if isinstance(result, int) and result:
            raise SystemExit(result)
    finally:
        sys.argv = original


def main() -> None:
    """Dispatch the selected compute command with its remaining arguments."""
    program = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(prog=program if program != "pytest" else "qrl-compute")
    parser.add_argument("command", choices=("capacity", "resources", "continuation", "worker"))
    args, rest = parser.parse_known_args()
    command_main: Callable[[], object]
    if args.command == "capacity":
        from compute.slurm.capacity import main as command_main
    elif args.command == "resources":
        from compute.slurm.resources import main as command_main
    elif args.command == "continuation":
        from compute.slurm.continuation import main as command_main
    else:
        from compute.slurm.worker_dispatch import main as command_main
    _forward(command_main, rest)
