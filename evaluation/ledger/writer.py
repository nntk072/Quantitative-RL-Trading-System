"""Write immutable chunked episode ledgers.

The writer refuses to write into a non-empty directory, writes every chunk to a
temporary name and renames it into place, and writes the manifest last. A
directory without ``ledger.json`` is therefore an incomplete write and is
rejected by the reader.

Two entry points share one commit path. :func:`write_episode_ledger` takes
in-memory rows. :class:`ChunkedTableWriter` takes a stream of record batches and
keeps at most one chunk of rows in memory, which is what compaction uses.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from artifacts.atomic import write_json_atomic

from .chunks import ChunkDescriptor, TableLayout, write_piece
from .schema import (
    DEFAULT_CHUNK_ROWS,
    LEDGER_SCHEMA_VERSION,
    LEDGER_TABLES,
    MANIFEST_NAME,
    TABLE_SCHEMAS,
    TRADES_COMPLETION_MARKER_KEY,
    EpisodeLedgerError,
    EpisodeLedgerSpec,
)


def write_episode_ledger(
    directory: str | Path,
    spec: EpisodeLedgerSpec,
    *,
    equity: Sequence[float | None],
    trades: Sequence[Mapping[str, Any]] = (),
    account_state: Sequence[Mapping[str, Any]] = (),
    breach_events: Sequence[Mapping[str, Any]] | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    trades_completion_marker_recorded: bool = True,
) -> Path:
    """Write one episode ledger as immutable chunks plus a commit manifest.

    Args:
        directory: New directory to create. It must not exist or must be empty.
        spec: Run-level fields recorded in the manifest.
        equity: End-of-bar equity values in bar order; ``None`` records a missing value.
        trades: Position lifecycle rows in source order.
        account_state: Per-step account snapshots in source order.
        breach_events: Ordered hard-breach rows, or ``None`` when breaches were not recorded.
        chunk_rows: Maximum rows per Parquet chunk, strictly positive.
        trades_completion_marker_recorded: ``False`` when the source rows carry no
            ``position_complete`` marker at all (legacy records). The reader then
            applies the legacy completion-inference rule instead of reading nulls
            as explicit markers. Rows must then leave ``position_complete`` unset.

    Returns:
        Path of the written manifest.

    Raises:
        EpisodeLedgerError: If the directory is not empty, the chunk size is invalid,
            a row cannot be represented in the typed schema, or a legacy marker
            contradicts ``trades_completion_marker_recorded``.
    """
    if chunk_rows <= 0:
        raise EpisodeLedgerError("chunk_rows must be positive")
    root = new_ledger_directory(directory)

    trade_rows = [_trade_row(i, row) for i, row in enumerate(trades)]
    if not trades_completion_marker_recorded and any(
        row["position_complete"] is not None for row in trade_rows
    ):
        raise EpisodeLedgerError(
            "trades without a completion marker must not carry position_complete values"
        )
    tables = _logical_tables(equity, trade_rows, account_state, breach_events)
    layouts: dict[str, TableLayout] = {}
    for name in LEDGER_TABLES:
        table = tables[name]
        layouts[name] = (table.num_rows, _write_table_chunks(root, name, table, chunk_rows))
    return write_committed_ledger(
        root,
        spec,
        breach_events_recorded=breach_events is not None,
        trades_completion_marker_recorded=trades_completion_marker_recorded,
        tables=layouts,
    )


def write_committed_ledger(
    root: Path,
    spec: EpisodeLedgerSpec,
    *,
    breach_events_recorded: bool,
    trades_completion_marker_recorded: bool,
    tables: Mapping[str, TableLayout],
) -> Path:
    """Write the manifest that commits chunks already present in a ledger directory.

    The manifest is the last file written. Its SHA-256 is the ledger identity.

    Args:
        root: Ledger directory whose table chunks are already written.
        spec: Run-level fields recorded in the manifest.
        breach_events_recorded: Whether the breach table reflects a recorded history.
        trades_completion_marker_recorded: Whether trades carry a completion marker.
        tables: Row total and chunk descriptors per logical table.

    Returns:
        Path of the written manifest.

    Raises:
        EpisodeLedgerError: If the tables do not cover exactly the ledger tables.
    """
    if set(tables) != set(LEDGER_TABLES):
        raise EpisodeLedgerError("manifest must declare exactly the ledger tables")
    manifest: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "initial_balance": float(spec.initial_balance),
        "periods_per_year": int(spec.periods_per_year),
        "n_sessions": int(spec.n_sessions),
        "n_breach_sessions": spec.n_breach_sessions,
        "breach_count": int(spec.breach_count),
        "completed_data_split": spec.completed_data_split,
        "account_state_trace_complete": spec.account_state_trace_complete,
        "breach_events_recorded": breach_events_recorded,
    }
    if not trades_completion_marker_recorded:
        manifest[TRADES_COMPLETION_MARKER_KEY] = False
    manifest["tables"] = {
        name: {"rows": tables[name][0], "chunks": tables[name][1]} for name in LEDGER_TABLES
    }
    write_json_atomic(root / MANIFEST_NAME, manifest, default=None)
    return root / MANIFEST_NAME


def _logical_tables(
    equity: Sequence[float | None],
    trade_rows: Sequence[Mapping[str, Any]],
    account_state: Sequence[Mapping[str, Any]],
    breach_events: Sequence[Mapping[str, Any]] | None,
) -> dict[str, pa.Table]:
    """Build the typed Arrow table of every logical ledger table.

    Args:
        equity: End-of-bar equity values in bar order.
        trade_rows: Typed lifecycle rows.
        account_state: Source account snapshots.
        breach_events: Source breach events, or ``None``.

    Returns:
        One typed table per logical table.
    """
    return {
        "equity": pa.Table.from_pylist(
            [{"bar_index": i, "equity": _optional_float(v)} for i, v in enumerate(equity)],
            schema=TABLE_SCHEMAS["equity"],
        ),
        "trades": pa.Table.from_pylist(list(trade_rows), schema=TABLE_SCHEMAS["trades"]),
        "account_state": pa.Table.from_pylist(
            [_account_row(i, row) for i, row in enumerate(account_state)],
            schema=TABLE_SCHEMAS["account_state"],
        ),
        "breach_events": pa.Table.from_pylist(
            [_breach_row(i, row) for i, row in enumerate(breach_events or ())],
            schema=TABLE_SCHEMAS["breach_events"],
        ),
    }


def new_ledger_directory(directory: str | Path) -> Path:
    """Create a new ledger directory, refusing one that already holds files.

    Args:
        directory: Requested ledger directory.

    Returns:
        The created directory path.

    Raises:
        EpisodeLedgerError: If the path exists and is not an empty directory.
    """
    root = Path(directory)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise EpisodeLedgerError(f"ledger directory must be new or empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_table_chunks(
    root: Path, name: str, table: pa.Table, chunk_rows: int
) -> list[ChunkDescriptor]:
    """Write one in-memory table as Parquet chunks and describe each chunk.

    Args:
        root: Ledger directory.
        name: Logical table name, used as the chunk subdirectory.
        table: Fully typed table to split.
        chunk_rows: Maximum rows per chunk.

    Returns:
        Chunk descriptors with relative path, SHA-256 and row count, in order.
    """
    if table.num_rows == 0:
        return []
    descriptors: list[ChunkDescriptor] = []
    for ordinal, start in enumerate(range(0, table.num_rows, chunk_rows)):
        descriptors.append(write_piece(root, name, ordinal, table.slice(start, chunk_rows)))
    return descriptors


def _optional_float(value: Any) -> float | None:
    """Convert a numeric cell to float; NaN is missing, infinities are preserved.

    Infinite values are kept so the engine can report them as invalid rather than
    silently treating them as missing data.

    Args:
        value: Source cell.

    Returns:
        Float value, or ``None`` when the cell is missing or NaN.

    Raises:
        EpisodeLedgerError: If the cell is not a number.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise EpisodeLedgerError(f"numeric ledger cell expected, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise EpisodeLedgerError(f"numeric ledger cell expected, got {value!r}") from exc
    return None if math.isnan(number) else number


def _optional_int(value: Any, name: str) -> int | None:
    """Convert a session or index cell to an integer, keeping missing values as ``None``.

    Args:
        value: Source cell.
        name: Column name used in the error message.

    Returns:
        Integer value or ``None``.

    Raises:
        EpisodeLedgerError: If the cell is a boolean or non-integer number.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise EpisodeLedgerError(f"{name} must be an integer or None, got {value!r}")
    return value


def _trade_row(index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    """Project one lifecycle row onto the typed ``trades`` schema.

    Args:
        index: Source position of the row.
        row: Source lifecycle row.

    Returns:
        Typed row keyed by schema column names.

    Raises:
        EpisodeLedgerError: If the event type is missing or the completion marker is not boolean.
    """
    position_id = row.get("position_id")
    event_type = row.get("type")
    if event_type is None:
        raise EpisodeLedgerError(f"trade row {index} has no event type")
    completion = row.get("position_complete")
    if completion is not None and not isinstance(completion, (bool, np.bool_)):
        raise EpisodeLedgerError(f"trade row {index} position_complete must be bool or None")
    return {
        "row_index": index,
        "position_id": None if position_id is None else str(position_id),
        "type": str(event_type),
        "pnl": _optional_float(row.get("pnl")),
        "net_pnl": _optional_float(row.get("net_pnl")),
        "position_complete": None if completion is None else bool(completion),
        "position_net_pnl": _optional_float(row.get("position_net_pnl")),
    }


def _account_row(index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    """Project one account snapshot onto the typed ``account_state`` schema.

    Args:
        index: Source position of the row.
        row: Source account snapshot.

    Returns:
        Typed row keyed by schema column names.
    """
    return {
        "row_index": index,
        "session_id": _optional_int(row.get("session_id"), "session_id"),
        "equity": _optional_float(row.get("equity")),
        "session_start_equity": _optional_float(row.get("session_start_equity")),
        "cumulative_payouts": _optional_float(row.get("cumulative_payouts")),
    }


def _breach_row(index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    """Project one hard-breach event onto the typed ``breach_events`` schema.

    Args:
        index: Source position of the event.
        row: Source breach event.

    Returns:
        Typed row keyed by schema column names.
    """
    return {
        "event_index": index,
        "session_id": _optional_int(row.get("session_id"), "session_id"),
    }
