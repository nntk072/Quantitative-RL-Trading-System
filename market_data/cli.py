"""Stable market-data command surface."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path


def _forward(callable_main: Callable[[], object], argv: list[str]) -> None:
    """Run a command entry point with ``sys.argv`` temporarily replaced.

    ``sys.argv`` becomes the original program name followed by ``argv`` for the duration of the
    call and is restored afterwards, even when the entry point raises.

    Args:
        callable_main: Entry point that parses ``sys.argv`` itself.
        argv: Arguments to present to the entry point, excluding the program name.
    """
    original = sys.argv
    try:
        sys.argv = [original[0], *argv]
        callable_main()
    finally:
        sys.argv = original


def main() -> None:
    """Dispatch the selected market-data command with its remaining arguments."""
    program = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(prog=program if program != "pytest" else "qrl-data")
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "discover",
            "prebuild-experiment-run-cache",
            "futures-fetch",
            "futures-validate",
            "futures-export",
            "futures-roll-ledger-publish",
        ),
    )
    args, rest = parser.parse_known_args()
    if args.command == "prepare":
        from market_data.commands.prepare import main as command_main
    elif args.command == "discover":
        from market_data.commands.discover import main as command_main
    elif args.command == "prebuild-experiment-run-cache":
        from market_data.commands.prebuild_experiment_run_cache import main as command_main
    else:

        def command_main() -> None:
            """Run the selected offline futures data command."""
            _futures_command(args.command, rest)

    _forward(command_main, rest)


def _futures_command(command: str, argv: list[str]) -> None:
    """Run the bounded, manifest-backed futures data CLI surface.

    Args:
        command: Selected ``futures-fetch``, ``futures-validate``, or ``futures-export`` command.
        argv: Remaining command-line arguments passed to that command's parser.
    """
    parser = argparse.ArgumentParser(prog=f"qrl-data {command}")
    if command == "futures-roll-ledger-publish":
        _publish_roll_ledger_cli(argv)
        return
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--approve-cost", action="store_true")
    args = parser.parse_args(argv)
    if command == "futures-fetch":
        if (
            args.budget_usd is None
            or not math.isfinite(args.budget_usd)
            or args.budget_usd <= 0
            or not args.approve_cost
        ):
            parser.error("fetch requires a positive --budget-usd and explicit --approve-cost")
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "command": command,
                        "status": "quote-unavailable",
                        "budget_usd": args.budget_usd,
                        "quoted_usd": None,
                        "download_started": False,
                        "reason": (
                            "provider quote and request scope are unavailable in this offline "
                            "CLI slice"
                        ),
                    }
                )
            )
            return
        parser.error("provider fetch is unavailable in this offline CLI slice")
    if args.dataset is None:
        parser.error("dataset path is required")
    from market_data.partitioned_bars import (
        publish_staged_directory_noreplace,
        resolve_dataset,
        verify_dataset,
    )

    dataset = resolve_dataset(args.dataset)
    verify_dataset(dataset)
    if command == "futures-validate":
        print(
            json.dumps(
                {
                    "identity": dataset.identity,
                    "event_kind": dataset.event_kind,
                    "row_count": dataset.row_count,
                    "verified": True,
                }
            )
        )
        return
    if command == "futures-export":
        if args.store is None:
            parser.error("--store is required for export")
        target = args.store / dataset.identity
        if target.exists():
            parser.error("export target already exists; immutable datasets cannot be overwritten")
        args.store.mkdir(parents=True, exist_ok=True)
        staging_root = Path(tempfile.mkdtemp(prefix=".futures-export-", dir=args.store))
        staged = staging_root / dataset.identity
        try:
            shutil.copytree(dataset.root, staged)
            exported = resolve_dataset(staged)
            verify_dataset(exported)
            if exported.identity != dataset.identity:
                parser.error("export verification produced a different dataset identity")
            publish_staged_directory_noreplace(staged, target)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
        print(
            json.dumps(
                {
                    "identity": dataset.identity,
                    "source": str(dataset.root),
                    "export": str(target),
                    "verified": True,
                }
            )
        )


def _publish_roll_ledger_cli(argv: list[str]) -> None:
    """Publish structural roll-ledger coverage while keeping source provenance unknown.

    Args:
        argv: CLI arguments following the ``futures-roll-ledger-publish`` command.

    Returns:
        ``None`` after printing the verified dataset identity and export paths.
    """
    parser = argparse.ArgumentParser(prog="qrl-data futures-roll-ledger-publish")
    parser.add_argument("records", type=Path, help="JSON array of per-session coverage records")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--instrument-master", type=Path, required=True)
    parser.add_argument("--instrument-id", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--raw-source-sha256", required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date-exclusive", required=True)
    parser.add_argument("--calendar-id", required=True)
    parser.add_argument("--calendar-revision-sha256", required=True)
    parser.add_argument("--expected-session-dates", required=True, help="comma-separated ISO dates")
    args = parser.parse_args(argv)
    from datetime import datetime

    import pyarrow as pa

    from market_data.event_schemas import FUTURES_ROLL_LEDGER_SCHEMA
    from market_data.futures.specs import load_instrument_master
    from market_data.partitioned_bars import publish_futures_roll_ledger_dataset

    try:
        rows = json.loads(args.records.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read roll-ledger records: {exc}")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        parser.error("roll-ledger records must be a JSON array of objects")
    for row in rows:
        for name in ("event_time", "available_at"):
            if isinstance(row.get(name), str):
                row[name] = datetime.fromisoformat(row[name].replace("Z", "+00:00"))
    try:
        table = pa.Table.from_pylist(rows, schema=FUTURES_ROLL_LEDGER_SCHEMA)
        published = publish_futures_roll_ledger_dataset(
            table,
            args.store,
            instrument_master=load_instrument_master(args.instrument_master),
            instrument_id=args.instrument_id,
            source_id=args.source_id,
            raw_source_sha256=args.raw_source_sha256,
            request_sha256=args.request_sha256,
            source_version=args.source_version,
            requested_start_date=args.start_date,
            requested_end_date_exclusive=args.end_date_exclusive,
            calendar_id=args.calendar_id,
            calendar_revision_sha256=args.calendar_revision_sha256,
            expected_session_dates=tuple(args.expected_session_dates.split(",")),
        )
    except (TypeError, ValueError, OSError) as exc:
        parser.error(f"roll-ledger publication failed: {exc}")
    print(
        json.dumps(
            {
                "identity": published.identity,
                "row_count": published.row_count,
                "provenance": "unknown",
                "verified": False,
            }
        )
    )
