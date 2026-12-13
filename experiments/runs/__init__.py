"""Stable experiment run workflow entry points."""

from __future__ import annotations


def run_experiment() -> int:
    """Run the experiment controller through its canonical composition root.

    Returns:
        Process exit code from ``main``.
    """
    from experiments.runs.execution import main

    return main()


__all__ = ["run_experiment"]
