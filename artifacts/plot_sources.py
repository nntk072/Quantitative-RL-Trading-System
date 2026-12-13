"""Plot-source manifest: the logs a run produced, their columns, and why an absent log is absent.

Training and campaign writers call :func:`record_plot_sources` once their files are final.
Figure code reads the manifest through :func:`require_plot_source` instead of guessing file
names or column keywords, so a missing input surfaces as a recorded reason rather than an
empty plot. The manifest describes what was written; it does not judge scientific validity.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256

PLOT_SOURCES_FILENAME = "plot_sources.json"
PLOT_SOURCES_SCHEMA_VERSION = 1
WRITTEN = "written"
NOT_WRITTEN = "not_written"
_DEFAULT_REASON = "not produced by this run"


@dataclass(frozen=True)
class PlotSource:
    """One recorded log: where it lives, its columns and size, or why it was not written."""

    kind: str
    status: str
    relative_path: str | None
    reason: str
    columns: tuple[str, ...]
    row_count: int | None
    sha256: str | None


def _csv_shape(path: Path) -> tuple[tuple[str, ...], int]:
    """Read a CSV file's header and count its data rows.

    Args:
        path: CSV file to read.

    Returns:
        The header names and the number of data rows.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = tuple(next(reader, ()))
        rows = sum(1 for _ in reader)
    return header, rows


def _relative(kind: str, relative: str | Path) -> Path:
    """Check that a manifest path is relative and stays inside the run.

    Args:
        kind: Source kind, named in the error message.
        relative: Path recorded relative to the run directory.

    Returns:
        The validated relative path.

    Raises:
        ValueError: If the path is absolute, escapes the run, or is empty.
    """
    if not kind.strip():
        raise ValueError("plot source kind must be non-empty")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not str(path).strip():
        raise ValueError(f"{kind}: path must be relative and stay inside the run: {relative}")
    return path


def record_plot_sources(
    root: str | Path,
    expected: Mapping[str, str | Path],
    *,
    reasons: Mapping[str, str] | None = None,
) -> Path:
    """Write ``plot_sources.json`` under ``root`` for every expected source kind.

    Args:
        root: Directory the expected relative paths are resolved against.
        expected: Source kind mapped to its path relative to ``root``.
        reasons: Source kind mapped to why an absent source was not written.

    Returns:
        Path of the written manifest.

    Raises:
        ValueError: If a kind is empty or a path is absolute or leaves ``root``.
    """
    base = Path(root)
    notes = dict(reasons or {})
    entries: list[dict[str, Any]] = []
    for kind, relative in sorted(expected.items()):
        rel = _relative(kind, relative)
        target = base / rel
        if target.is_file():
            columns, rows = _csv_shape(target) if target.suffix == ".csv" else ((), None)
            entries.append(
                {
                    "kind": kind,
                    "status": WRITTEN,
                    "relative_path": rel.as_posix(),
                    "reason": "",
                    "columns": list(columns),
                    "row_count": rows,
                    "sha256": file_sha256(target),
                }
            )
        else:
            entries.append(
                {
                    "kind": kind,
                    "status": NOT_WRITTEN,
                    "relative_path": None,
                    "reason": notes.get(kind, _DEFAULT_REASON),
                    "columns": [],
                    "row_count": None,
                    "sha256": None,
                }
            )
    payload = {"schema_version": PLOT_SOURCES_SCHEMA_VERSION, "sources": entries}
    return write_json_atomic(base / PLOT_SOURCES_FILENAME, payload)


def read_plot_sources(root: str | Path) -> dict[str, PlotSource]:
    """Load the sources recorded under ``root``, keyed by kind.

    Args:
        root: Run directory holding the manifest.

    Returns:
        Recorded sources keyed by kind.

    Raises:
        FileNotFoundError: If ``root`` has no manifest.
        ValueError: If the manifest's schema version is not the one this reader supports.
    """
    path = Path(root) / PLOT_SOURCES_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PLOT_SOURCES_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: schema version {payload.get('schema_version')!r} is not supported"
        )
    return {
        entry["kind"]: PlotSource(
            kind=entry["kind"],
            status=entry["status"],
            relative_path=entry["relative_path"],
            reason=entry["reason"],
            columns=tuple(entry["columns"]),
            row_count=entry["row_count"],
            sha256=entry["sha256"],
        )
        for entry in payload["sources"]
    }


def require_plot_source(root: str | Path, kind: str) -> Path:
    """Return the path of a written source, or raise with the recorded reason it is missing.

    Args:
        root: Run directory holding the manifest.
        kind: Source kind to look up.

    Returns:
        Path of the written source under root.

    Raises:
        KeyError: If ``kind`` was never recorded under ``root``.
        FileNotFoundError: If the source was recorded as not written.
    """
    sources = read_plot_sources(root)
    if kind not in sources:
        raise KeyError(f"{kind}: not recorded under {root}")
    source = sources[kind]
    if source.status != WRITTEN or source.relative_path is None:
        raise FileNotFoundError(f"{kind} was not written under {root}: {source.reason}")
    return Path(root) / source.relative_path
