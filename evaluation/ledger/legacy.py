"""Convert legacy run-artifact CSV tables into a v1 episode ledger.

The legacy run writer stores one split as ``equity.csv``, ``trades.csv``,
``account_state_trace.csv`` and ``breach_events.csv``. This module reads those
files and writes the same content as a chunked v1 ledger, so the engine can
evaluate retained runs without the original simulator.

Conversion rules:

- A missing ``equity.csv`` is an empty equity path. The engine then reports the
  episode as invalid instead of inventing observations.
- A ``trades.csv`` without a ``position_complete`` column is written with the
  marker flag cleared. The engine then applies the legacy completion-inference
  rule, exactly as the existing reduction does for records without a marker.
- A missing ``breach_events.csv`` means breaches were not recorded.
- A missing ``account_state_trace.csv`` is accepted only when the caller's spec
  declares the account trace incomplete.

Cells are read as text, so no column is silently re-typed by the CSV parser.
Empty cells become missing values. Numbers and booleans are parsed explicitly,
and a malformed cell raises instead of being coerced.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from .schema import DEFAULT_CHUNK_ROWS, EpisodeLedgerError, EpisodeLedgerSpec
from .writer import write_episode_ledger

EQUITY_FILE: Final = "equity.csv"
TRADES_FILE: Final = "trades.csv"
ACCOUNT_STATE_FILE: Final = "account_state_trace.csv"
BREACH_EVENTS_FILE: Final = "breach_events.csv"


def convert_legacy_run_artifacts(
    run_dir: str | Path,
    destination: str | Path,
    spec: EpisodeLedgerSpec,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> Path:
    """Write the legacy CSV tables of one split as a committed v1 episode ledger.

    Args:
        run_dir: Split directory that holds the legacy CSV files.
        destination: New or empty directory for the ledger.
        spec: Run-level fields. They are not stored in the CSV files, so the caller
            supplies them from the run summary.
        chunk_rows: Maximum rows per Parquet chunk, strictly positive.

    Returns:
        Path of the written manifest.

    Raises:
        EpisodeLedgerError: If a required file is absent, a cell is malformed, or the
            spec declares a complete account trace that the run does not contain.
    """
    root = Path(run_dir)
    equity = _equity_values(_read_optional(root / EQUITY_FILE))
    trades_frame = _read_optional(root / TRADES_FILE)
    trades, marker_recorded = _trade_rows(trades_frame)
    account_frame = _read_optional(root / ACCOUNT_STATE_FILE)
    if account_frame is None and spec.account_state_trace_complete:
        raise EpisodeLedgerError(
            f"spec declares a complete account trace but {ACCOUNT_STATE_FILE} is absent"
        )
    account_state = _account_rows(account_frame)
    breach_frame = _read_optional(root / BREACH_EVENTS_FILE)
    breach_events = None if breach_frame is None else _breach_rows(breach_frame)
    return write_episode_ledger(
        destination,
        spec,
        equity=equity,
        trades=trades,
        account_state=account_state,
        breach_events=breach_events,
        chunk_rows=chunk_rows,
        trades_completion_marker_recorded=marker_recorded,
    )


def _read_optional(path: Path) -> pd.DataFrame | None:
    """Read one CSV file as text cells, or return ``None`` when it is absent.

    Args:
        path: CSV file path.

    Returns:
        Frame with every cell as text, or ``None`` when the file does not exist.

    Raises:
        EpisodeLedgerError: If the file exists but cannot be parsed.
    """
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, dtype=str)
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        raise EpisodeLedgerError(f"legacy table is unreadable: {path}") from exc


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return rows as mappings whose missing cells are ``None``.

    Args:
        frame: Text-cell frame.

    Returns:
        One mapping per row.
    """
    return [
        {str(key): _cell(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _cell(value: Any) -> Any:
    """Map a pandas missing value to ``None`` and keep other cells unchanged.

    Args:
        value: Raw cell.

    Returns:
        ``None`` for a missing cell, otherwise the cell.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _number_cell(value: Any, name: str) -> float | None:
    """Parse a numeric text cell, keeping missing cells as ``None``.

    Args:
        value: Text cell.
        name: Column name used in the error message.

    Returns:
        Float value, or ``None`` for a missing cell.

    Raises:
        EpisodeLedgerError: If the text is not a number.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise EpisodeLedgerError(f"{name} is not numeric: {value!r}") from exc
    return None if math.isnan(number) else number


def _integer_cell(value: Any, name: str) -> int | None:
    """Parse an integer-valued text cell, keeping missing cells as ``None``.

    Args:
        value: Text cell, for example ``"3"`` or ``"3.0"``.
        name: Column name used in the error message.

    Returns:
        Integer value, or ``None`` for a missing cell.

    Raises:
        EpisodeLedgerError: If the text is not an integer value.
    """
    number = _number_cell(value, name)
    if number is None:
        return None
    if not number.is_integer():
        raise EpisodeLedgerError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _boolean_cell(value: Any, name: str) -> bool | None:
    """Parse a boolean text cell, keeping missing cells as ``None``.

    Args:
        value: Text cell.
        name: Column name used in the error message.

    Returns:
        Boolean value, or ``None`` for a missing cell.

    Raises:
        EpisodeLedgerError: If the text is not a recognised boolean.
    """
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "1.0"}:
        return True
    if normalized in {"false", "0", "0.0"}:
        return False
    raise EpisodeLedgerError(f"{name} must be a boolean, got {value!r}")


def _equity_values(frame: pd.DataFrame | None) -> list[float | None]:
    """Return the equity column of ``equity.csv`` in bar order.

    Args:
        frame: Parsed ``equity.csv``, or ``None`` when absent.

    Returns:
        One value per bar; missing cells are ``None``.

    Raises:
        EpisodeLedgerError: If the file exists without an ``equity`` column.
    """
    if frame is None:
        return []
    if "equity" not in frame.columns:
        raise EpisodeLedgerError(f"{EQUITY_FILE} has no equity column")
    return [_number_cell(value, "equity") for value in frame["equity"].tolist()]


def _trade_rows(frame: pd.DataFrame | None) -> tuple[list[dict[str, Any]], bool]:
    """Return lifecycle rows and whether the file carries a completion marker.

    Args:
        frame: Parsed ``trades.csv``, or ``None`` when absent.

    Returns:
        Rows keyed by ledger field names, and the marker-recorded flag. A file with no
        ``position_complete`` column yields ``False`` and rows without the marker.
    """
    if frame is None:
        return [], True
    marker_recorded = "position_complete" in frame.columns
    rows: list[dict[str, Any]] = []
    for raw in _records(frame):
        row = dict(raw)
        row["position_complete"] = (
            _boolean_cell(raw.get("position_complete"), "position_complete")
            if marker_recorded
            else None
        )
        rows.append(row)
    return rows, marker_recorded


def _account_rows(frame: pd.DataFrame | None) -> list[Mapping[str, Any]]:
    """Return account snapshot rows with typed session identifiers.

    Args:
        frame: Parsed ``account_state_trace.csv``, or ``None`` when absent.

    Returns:
        Snapshot mappings with ``session_id`` as an integer or ``None``, and the numeric
        fields as text for the writer to parse.

    Raises:
        EpisodeLedgerError: If a session identifier is not an integer.
    """
    if frame is None:
        return []
    rows: list[Mapping[str, Any]] = []
    for raw in _records(frame):
        row = dict(raw)
        row["session_id"] = _integer_cell(raw.get("session_id"), "session_id")
        rows.append(row)
    return rows


def _breach_rows(frame: pd.DataFrame) -> list[Mapping[str, Any]]:
    """Return breach events with typed session identifiers.

    Args:
        frame: Parsed ``breach_events.csv``.

    Returns:
        Event mappings whose ``session_id`` is an integer or ``None``.

    Raises:
        EpisodeLedgerError: If a session identifier is not an integer.
    """
    rows: list[Mapping[str, Any]] = []
    for raw in _records(frame):
        rows.append({"session_id": _integer_cell(raw.get("session_id"), "session_id")})
    return rows
