"""Command line for the result registry: rebuild, status, compare, incomplete, resources, lineage.

``python -m experiments.registry.cli --root DIR <command>`` runs one read or
rebuild. Queries read only the rebuildable read model and rebuild it first when it
is stale. Failures exit with status 2 and a message on standard error; nothing is
printed as a partial result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from artifacts.blobs import BlobStore
from market_data.dataset_sql import ReadModelBusyError

from . import queries
from .projection import open_registry, rebuild_registry
from .records import RegistryIntegrityError, RegistryLayout
from .schema import TABLES


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.registry.cli")
    parser.add_argument("--root", required=True, type=Path, help="registry root directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("rebuild", help="rebuild the read model from canonical publications")
    for name, help_text in (
        ("status", "attempt counts and table row counts"),
        ("incomplete", "attempts that failed, are running, or have no evaluation"),
    ):
        commands.add_parser(name, help=help_text).add_argument(
            "--format", choices=queries.FORMATS, default="md"
        )
    compare = commands.add_parser("compare", help="arm, seed and metric comparison")
    compare.add_argument("--study", default=None)
    compare.add_argument("--metric", default=None)
    compare.add_argument("--format", choices=queries.FORMATS, default="csv")
    resources = commands.add_parser("resources", help="resource totals per attempt")
    resources.add_argument("--attempt", default=None)
    resources.add_argument("--format", choices=queries.FORMATS, default="md")
    lineage = commands.add_parser("lineage", help="trace one metric to its event rows")
    lineage.add_argument("--evaluation", required=True)
    lineage.add_argument("--metric", required=True)
    lineage.add_argument("--window", default=None)
    lineage.add_argument("--table", default="trades")
    return parser


def _row_counts(con: Any) -> queries.Table:
    """Return the stored row count of every registry table.

    Args:
        con: Read-only connection.

    Returns:
        Table name and row count per table.
    """
    rows = [
        (table.name, int(con.execute(f"SELECT count(*) FROM {table.name}").fetchone()[0]))
        for table in TABLES
    ]
    return queries.Table(columns=("table", "rows"), rows=tuple(rows))


def run(argv: Sequence[str] | None = None) -> str:
    """Execute one command and return its output text.

    Args:
        argv: Command line arguments without the program name.

    Returns:
        The text to print.

    Raises:
        RegistryIntegrityError: If canonical data fails a check.
        ReadModelBusyError: If the read model is stale and another writer holds the lock.
        LookupError: If a requested evaluation, metric or attempt does not exist.
    """
    args = _parser().parse_args(argv)
    layout = RegistryLayout(args.root)
    blobs = BlobStore(layout.blobs)
    if args.command == "rebuild":
        report = rebuild_registry(layout, blobs)
        payload: dict[str, Any] = {
            "publications": report.publications,
            "fingerprint": report.fingerprint,
            "row_counts": dict(report.row_counts),
            "duplicate_rows": dict(report.duplicate_rows),
            "blobs_verified": report.blobs_verified,
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"
    con = open_registry(layout, blobs)
    try:
        if args.command == "lineage":
            found = queries.lineage(
                con,
                blobs,
                evaluation_id=args.evaluation,
                metric=args.metric,
                event_table=args.table,
                window=args.window,
            )
            return (
                json.dumps(
                    {
                        "metric": found.metric,
                        "evaluation": found.evaluation,
                        "attempt": found.attempt,
                        "run": found.run,
                        "memberships": list(found.memberships),
                        "config_path": found.config_path,
                        "ledger_chunks": list(found.ledger_chunks),
                        "event_table": found.event_table,
                        "event_rows": list(found.event_rows),
                    },
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                + "\n"
            )
        if args.command == "compare":
            table = queries.compare_metrics(con, study_id=args.study, metric=args.metric)
            return queries.render(table, args.format)
        if args.command == "incomplete":
            return queries.render(queries.incomplete_attempts(con), args.format)
        if args.command == "resources":
            return queries.render(queries.resource_use(con, attempt_id=args.attempt), args.format)
        table = queries.status_summary(con)
        return (
            queries.render(table, args.format)
            + "\n"
            + queries.render(_row_counts(con), args.format)
        )
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and map failures to exit status 2.

    Args:
        argv: Command line arguments without the program name.

    Returns:
        Process exit status.
    """
    try:
        output = run(argv)
    except (RegistryIntegrityError, ReadModelBusyError, LookupError) as exc:
        print(f"registry error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
