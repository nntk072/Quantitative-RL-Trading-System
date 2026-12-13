#!/usr/bin/env python3
"""Print DuckDB run metrics for one chunked episode ledger directory.

The ledger manifest is validated first. Every equity and trade chunk is then checked against its
manifest SHA-256, schema and row count before DuckDB reads it. No database file is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evaluation.ledger.reader import EpisodeLedger, open_episode_ledger
from evaluation.ledger.schema import TABLE_SCHEMAS
from market_data import dataset_sql as sql


def _chunk_refs(ledger: EpisodeLedger, table: str) -> list[tuple[str, str, int]]:
    """Return the manifest's ``(relative path, SHA-256, rows)`` entries for one table.

    Args:
        ledger: Opened episode ledger.
        table: Logical table name.

    Returns:
        Chunk references in manifest order.
    """
    return [(chunk.relative_path, chunk.sha256, chunk.rows) for chunk in ledger.table_chunks[table]]


def build_report(ledger_dir: Path) -> dict[str, Any]:
    """Verify a ledger's equity and trade chunks and return their DuckDB run metrics.

    Args:
        ledger_dir: Episode ledger directory containing ``ledger.json``.

    Returns:
        A JSON-ready report with the ledger identity and both summaries.

    Raises:
        ValueError: When the manifest is invalid or a chunk fails verification.
    """
    ledger = open_episode_ledger(ledger_dir)
    equity_files = sql.verified_chunk_files(
        ledger.directory, _chunk_refs(ledger, "equity"), TABLE_SCHEMAS["equity"]
    )
    trade_files = sql.verified_chunk_files(
        ledger.directory, _chunk_refs(ledger, "trades"), TABLE_SCHEMAS["trades"]
    )
    con = sql.open_ephemeral_connection()
    try:
        equity = sql.equity_run_metrics_sql(con, equity_files)
        trades = sql.trade_run_metrics_sql(con, trade_files)
    finally:
        con.close()
    return {
        "identity": ledger.identity,
        "engine": "duckdb",
        "equity": asdict(equity),
        "trades": asdict(trades),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the metrics query and print the report as JSON.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, two when the ledger or a chunk is rejected.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ledger", type=Path, help="Episode ledger directory (ledger.json).")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.ledger)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
