"""Stable evaluation command surface."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path


def _forward(callable_main: Callable[[], object], argv: list[str]) -> None:
    """Run ``callable_main`` with ``argv`` as ``sys.argv[1:]``, restoring ``sys.argv`` afterwards.

    Args:
        callable_main: Entry point to call with ``argv`` installed as ``sys.argv``.
        argv: Arguments to install as ``sys.argv[1:]`` for the call.
    """
    original = sys.argv
    try:
        sys.argv = [original[0], *argv]
        callable_main()
    finally:
        sys.argv = original


def main() -> None:
    """Dispatch the evaluation command-line workflow."""
    choices = ("reanalyze",)
    argv = sys.argv[1:]
    if argv and argv[0] in choices:
        command = argv[0]
        rest = argv[1:]
    else:
        program = Path(sys.argv[0]).name
        parser = argparse.ArgumentParser(prog=program if program != "pytest" else "qrl-evaluate")
        parser.add_argument("command", choices=choices)
        args, rest = parser.parse_known_args(argv)
        command = args.command
    if any(token in {"-h", "--help"} for token in rest):
        from evaluation.reanalysis.cli import build_reanalysis_parser

        parser = build_reanalysis_parser()
        parser.prog = f"{sys.argv[0]} {command}"
        parser.parse_args(rest)
        return
    from evaluation.reanalysis.checkpoint_reanalysis import main as command_main

    _forward(command_main, rest)


if __name__ == "__main__":
    main()
