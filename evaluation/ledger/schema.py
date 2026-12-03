"""Typed schema of the chunked episode ledger consumed by the evaluation engine.

An episode ledger is one directory holding a ``ledger.json`` manifest and,
per logical table, a sequence of immutable Parquet chunks. The manifest is
written last and acts as the commit marker. Every chunk is listed with its
SHA-256 and row count, so readers verify bytes before decoding them.

Tables (one row per source event, ordered by an explicit contiguous index):

- ``equity``: one end-of-bar account valuation per bar (``bar_index``).
- ``trades``: position lifecycle rows as produced by the trade ledger (``row_index``).
- ``account_state``: per-step account snapshots grouped by session (``row_index``).
- ``breach_events``: ordered hard-breach events (``event_index``).

Nullable columns carry explicit missing values; the engine never coerces a
missing value to zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]

LEDGER_SCHEMA_VERSION: Final = "qrl.episode_ledger.v1"
MANIFEST_NAME: Final = "ledger.json"
LEDGER_TABLES: Final = ("equity", "trades", "account_state", "breach_events")
INDEX_COLUMNS: Final[dict[str, str]] = {
    "equity": "bar_index",
    "trades": "row_index",
    "account_state": "row_index",
    "breach_events": "event_index",
}
DEFAULT_CHUNK_ROWS: Final = 1_000_000
# Manifest key written only when trades carry no completion marker (legacy records).
# An absent key means the marker is recorded, so every ledger written before this key
# existed keeps its meaning and its identity.
TRADES_COMPLETION_MARKER_KEY: Final = "trades_completion_marker_recorded"

TABLE_SCHEMAS: Final[dict[str, pa.Schema]] = {
    "equity": pa.schema(
        [pa.field("bar_index", pa.int64(), nullable=False), pa.field("equity", pa.float64())]
    ),
    "trades": pa.schema(
        [
            pa.field("row_index", pa.int64(), nullable=False),
            pa.field("position_id", pa.string()),
            pa.field("type", pa.string()),
            pa.field("pnl", pa.float64()),
            pa.field("net_pnl", pa.float64()),
            pa.field("position_complete", pa.bool_()),
            pa.field("position_net_pnl", pa.float64()),
        ]
    ),
    "account_state": pa.schema(
        [
            pa.field("row_index", pa.int64(), nullable=False),
            pa.field("session_id", pa.int64()),
            pa.field("equity", pa.float64()),
            pa.field("session_start_equity", pa.float64()),
            pa.field("cumulative_payouts", pa.float64()),
        ]
    ),
    "breach_events": pa.schema(
        [
            pa.field("event_index", pa.int64(), nullable=False),
            pa.field("session_id", pa.int64()),
        ]
    ),
}


class EpisodeLedgerError(ValueError):
    """A ledger is structurally invalid, incomplete, or fails its integrity checks."""


@dataclass(frozen=True)
class EpisodeLedgerSpec:
    """Run-level fields that accompany the tables of one episode ledger.

    Attributes:
        initial_balance: Account balance before the first bar, strictly positive.
        periods_per_year: Bars per year used to annualise ratios, strictly positive.
        n_sessions: Number of trading sessions in the run, nonnegative.
        n_breach_sessions: Distinct sessions with a breach when known, else ``None``.
        breach_count: Caller-supplied breach count retained for compatibility.
        completed_data_split: Whether evaluation reached the declared split end;
            ``None`` when unknown.
        account_state_trace_complete: Whether the account trace covers every step.
    """

    initial_balance: float
    periods_per_year: int
    n_sessions: int
    n_breach_sessions: int | None
    breach_count: int
    completed_data_split: bool | None
    account_state_trace_complete: bool

    def __post_init__(self) -> None:
        """Reject run-level values that cannot describe a valid episode.

        Raises:
            EpisodeLedgerError: If a field is outside its declared domain.
        """
        if not _is_finite_number(self.initial_balance) or self.initial_balance <= 0:
            raise EpisodeLedgerError("initial_balance must be a positive finite number")
        if _is_bool(self.periods_per_year) or not _is_int(self.periods_per_year):
            raise EpisodeLedgerError("periods_per_year must be a positive integer")
        if self.periods_per_year <= 0:
            raise EpisodeLedgerError("periods_per_year must be a positive integer")
        _require_nonnegative_int(self.n_sessions, "n_sessions")
        _require_nonnegative_int(self.breach_count, "breach_count")
        if self.n_breach_sessions is not None:
            _require_nonnegative_int(self.n_breach_sessions, "n_breach_sessions")
        if self.completed_data_split is not None and not isinstance(
            self.completed_data_split, bool
        ):
            raise EpisodeLedgerError("completed_data_split must be a bool or None")
        if not isinstance(self.account_state_trace_complete, bool):
            raise EpisodeLedgerError("account_state_trace_complete must be a bool")


def _is_bool(value: Any) -> bool:
    """Return whether a value is a bool, which must not pass as an integer count.

    Args:
        value: Candidate value.

    Returns:
        ``True`` for ``bool`` and NumPy bool scalars.
    """
    return isinstance(value, (bool, np.bool_))


def _is_int(value: Any) -> bool:
    """Return whether a value is an integer, excluding booleans.

    Args:
        value: Candidate value.

    Returns:
        ``True`` for Python or NumPy integers that are not booleans.
    """
    return isinstance(value, (int, np.integer)) and not _is_bool(value)


def _is_finite_number(value: Any) -> bool:
    """Return whether a value is a finite real number and not a boolean.

    Args:
        value: Candidate value.

    Returns:
        ``True`` when the value is a finite int or float.
    """
    if _is_bool(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _require_nonnegative_int(value: Any, name: str) -> None:
    """Require a nonnegative integer run-level count.

    Args:
        value: Candidate count.
        name: Field name used in the error message.

    Raises:
        EpisodeLedgerError: If the value is not a nonnegative integer.
    """
    if not _is_int(value) or value < 0:
        raise EpisodeLedgerError(f"{name} must be a nonnegative integer")
