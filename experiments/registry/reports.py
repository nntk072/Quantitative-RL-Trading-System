"""CSV, JSON and Markdown reports of the result registry, each regenerated from one read-only query.

Every report is one query rendered by :func:`experiments.registry.queries.render`. A report file is
therefore the same text the command line prints for the same read model, and it can be regenerated
at any time from the rebuildable projection. Reports are never edited by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import duckdb

from artifacts.atomic import write_text_atomic

from . import queries
from .schema import TABLES

REPORT_NAMES: Final[tuple[str, ...]] = ("compare", "incomplete", "resources", "status")


def row_counts(con: duckdb.DuckDBPyConnection) -> queries.Table:
    """Return the stored row count of every registry table.

    Args:
        con: Read-only connection.

    Returns:
        Table name and row count per table, in declaration order.
    """
    rows: list[tuple[Any, ...]] = []
    for table in TABLES:
        count = con.execute(f"SELECT count(*) FROM {table.name}").fetchone()
        if count is None:
            raise LookupError(f"count of {table.name} returned no row")
        rows.append((table.name, int(count[0])))
    return queries.Table(columns=("table", "rows"), rows=tuple(rows))


def status_report(con: duckdb.DuckDBPyConnection, fmt: str) -> str:
    """Return attempt counts by state followed by the stored row count of every table.

    Args:
        con: Read-only connection.
        fmt: One of ``csv``, ``json`` or ``md``.

    Returns:
        The rendered status text.
    """
    return (
        queries.render(queries.status_summary(con), fmt)
        + "\n"
        + queries.render(row_counts(con), fmt)
    )


def render_report(con: duckdb.DuckDBPyConnection, name: str, fmt: str) -> str:
    """Render one named report with its default, unfiltered query.

    Args:
        con: Read-only connection.
        name: One of :data:`REPORT_NAMES`.
        fmt: One of ``csv``, ``json`` or ``md``.

    Returns:
        The rendered report text.

    Raises:
        ValueError: If the report or the format is unknown.
    """
    if name == "compare":
        return queries.render(queries.compare_metrics(con), fmt)
    if name == "incomplete":
        return queries.render(queries.incomplete_attempts(con), fmt)
    if name == "resources":
        return queries.render(queries.resource_use(con), fmt)
    if name == "status":
        return status_report(con, fmt)
    raise ValueError(f"unknown report {name!r}; expected one of {REPORT_NAMES}")


def write_reports(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
    *,
    formats: Sequence[str] = queries.FORMATS,
) -> tuple[Path, ...]:
    """Write every report in every format into a directory, replacing earlier files atomically.

    Every report is rendered before any file is written, so a failed query leaves the earlier
    reports in place. Each file is then replaced by an atomic rewrite.

    Args:
        con: Read-only connection to a current read model.
        out_dir: Directory that receives the reports; created when missing.
        formats: Formats to write, each one of ``csv``, ``json`` or ``md``.

    Returns:
        Paths of the written files, in report then format order.

    Raises:
        ValueError: If a format is unknown. No file is written for an unknown format.
    """
    unknown = [fmt for fmt in formats if fmt not in queries.FORMATS]
    if unknown:
        raise ValueError(f"unknown format(s) {unknown!r}; expected one of {queries.FORMATS}")
    rendered = [
        (out_dir / f"{name}.{fmt}", render_report(con, name, fmt))
        for name in REPORT_NAMES
        for fmt in formats
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    return tuple(write_text_atomic(path, text) for path, text in rendered)


__all__ = ["REPORT_NAMES", "render_report", "row_counts", "status_report", "write_reports"]
