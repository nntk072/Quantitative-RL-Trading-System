"""Stable training command surface."""

from __future__ import annotations

import sys
from collections.abc import Callable


def _forward(callable_main: Callable[[], object], argv: list[str]) -> None:
    """Run a command entry point with ``sys.argv`` temporarily replaced by ``argv``.

    Args:
        callable_main: Entry point to call without arguments; it reads ``sys.argv``.
        argv: Arguments forwarded to the entry point, with the program name prepended.

    Raises:
        SystemExit: When the entry point returns a non-zero integer.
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
    """Dispatch the selected training subcommand and its arguments."""
    from compute.slurm.inventory import read_inventory
    from compute.slurm.thread_limits import apply_process_torch_threads

    apply_process_torch_threads(max(1, read_inventory().granted_cpus))
    argv = sys.argv[1:]
    commands = {"train", "backtest", "baselines", "lstm-baseline", "vae"}
    command = argv[0] if argv and argv[0] in commands else "train"
    rest = argv[1:] if argv and argv[0] in commands else argv

    command_main: Callable[[], object]
    if command == "train":
        help_tokens = rest[: rest.index("--")] if "--" in rest else rest
        if any(token in {"-h", "--help"} for token in help_tokens):
            from training.cli_arguments import build_train_parser

            build_train_parser().parse_args(rest)
        from training.runner.training import main as command_main
    elif command == "backtest":
        from training.runner.backtest import main as command_main
    elif command == "baselines":
        from training.runner.baselines import main as command_main
    elif command == "lstm-baseline":
        from training.runner.lstm_baseline import main as command_main
    else:
        from training.runner.vae import main as command_main

    _forward(command_main, rest)
