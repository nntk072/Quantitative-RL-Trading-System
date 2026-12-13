#!/usr/bin/env python3
"""Re-admit one terminal attempt under the current artifact validator and write a separate record.

The job record in experiment_run.json is not changed. The record is written once under
reports/attempt_reverifications/; an existing record is refused, not overwritten. Exit status is 0
when the attempt is admitted and 1 when it is not (the record is written either way).

usage:
  PYTHONPATH=<repo> python reverify_failed_attempt.py --experiment-run-dir <run dir> --run-key <variant__seedN>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.runs.attempt_reverification import reverify_attempt, write_reverification


def main(argv: list[str] | None = None) -> int:
    """Re-verify one attempt, write its reverification record, and report admission.

    Prints the record path, then ``admitted=<bool> reason=<reason or ->``.
    Errors raised by ``reverify_attempt`` and ``write_reverification`` propagate unchanged.

    Args:
        argv: Argument list without the program name, or ``None`` to read ``sys.argv``.

    Returns:
        ``0`` when the attempt is admitted, ``1`` when it is not.

    Raises:
        SystemExit: If argument parsing fails, including a missing required option.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment-run-dir", type=Path, required=True)
    parser.add_argument("--run-key", required=True, help="job key, such as variant__seed42")
    args = parser.parse_args(argv)
    record = reverify_attempt(args.experiment_run_dir, args.run_key)
    path = write_reverification(args.experiment_run_dir, record)
    print(path, flush=True)
    print(f"admitted={record['admitted']} reason={record['reason'] or '-'}", flush=True)
    return 0 if record["admitted"] else 1


if __name__ == "__main__":
    sys.exit(main())
