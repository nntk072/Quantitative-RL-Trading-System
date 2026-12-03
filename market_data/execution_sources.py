"""Pull sources of integer-tick market events for the native execution engine (NATIVE-EXECUTION).

Each source reads one local input through the existing market-data reader and yields events in
the order the engine requires: ascending ``(time_ns, seq)``. The events carry prices in integer
ticks of a caller-supplied tick size, as ``native/execution`` does. The Rust trait this mirrors is
``MarketEventSource::next_event``: :meth:`next_event` returns the next event or ``None`` when the
source is exhausted.

Failure policy: a table or file with a layout, row or price that the reader refuses, or a price
that is not an integer number of ticks, raises ``ValueError``. Nothing is silently dropped, and no
schema or time zone is invented. MT5 rows whose Helsinki wall-clock time is ambiguous or
nonexistent are not converted; they are kept on :attr:`Mt5CsvBarSource.problems` for quarantine.
The MT5 ``SPREAD`` column is not part of the bar layout, so these sources never set a recorded
spread: the engine's configured default spread applies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from market_data.arrow_schemas import (
    BAR_SCHEMA,
    QUOTE_SCHEMA,
    RowProblem,
    _as_ns,
    _column,
    mt5_export_to_bars,
    validate_bars,
    validate_quotes,
)
from market_data.schema_registry import require_layout

_TICK_TOLERANCE = 1e-6
_MAX_U64 = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class NativeBar:
    """One completed bar in integer ticks. ``time_ns`` is the open, ``close_time_ns`` the end."""

    time_ns: int
    seq: int
    close_time_ns: int
    open: int
    high: int
    low: int
    close: int


@dataclass(frozen=True, slots=True)
class NativeQuote:
    """One bid/ask quote in integer ticks."""

    time_ns: int
    seq: int
    bid: int
    ask: int


NativeEvent = NativeBar | NativeQuote


def _ticks(values: np.ndarray[Any, Any], tick_size: float, label: str) -> np.ndarray[Any, Any]:
    """Convert prices to int64 ticks, refusing any price that is not an integer number of ticks.

    Args:
        values: Price column to convert.
        tick_size: Price size of one tick.
        label: Column name used in the refusal message.

    Returns:
        The prices as int64 tick counts.

    Raises:
        ValueError: If a price is not a whole number of ticks.
    """
    scaled = np.asarray(values, dtype=np.float64) / tick_size
    rounded = np.rint(scaled)
    off = np.flatnonzero(np.abs(scaled - rounded) > _TICK_TOLERANCE)
    if off.size:
        index = int(off[0])
        raise ValueError(
            f"{label} at row {index} ({values[index]!r}) is not a whole number of ticks "
            f"of size {tick_size!r}"
        )
    return rounded.astype(np.int64)


def _check_tick_size(tick_size: float) -> None:
    """Refuse a tick size that is not a finite positive number.

    Args:
        tick_size: Price size of one tick.

    Raises:
        ValueError: If the tick size is not finite and positive.
    """
    if not np.isfinite(tick_size) or tick_size <= 0:
        raise ValueError("tick_size must be a finite positive number")


def _check_sequence(seq: np.ndarray[Any, Any]) -> None:
    """Refuse a source sequence outside the unsigned 64-bit range.

    Args:
        seq: Source sequence column.

    Raises:
        ValueError: If a sequence value is negative or above the 64-bit maximum.
    """
    if seq.size and (int(seq.min()) < 0 or int(seq.max()) > _MAX_U64):
        raise ValueError("source_sequence must be a non-negative 64-bit value")


def _check_single_instrument(table: pa.Table) -> None:
    """Refuse a table that carries more than one instrument.

    Args:
        table: Table whose instrument column is checked.

    Raises:
        ValueError: If the table carries more than one instrument.
    """
    if table.num_rows and len(set(_column(table, "instrument_id").tolist())) != 1:
        raise ValueError("an execution source carries exactly one instrument")


def _check_strictly_increasing(events: Sequence[NativeEvent]) -> None:
    """Refuse events whose ``(time_ns, seq)`` keys are not strictly increasing.

    Args:
        events: Events in the order they will be served.

    Raises:
        ValueError: If two consecutive keys are equal or out of order.
    """
    previous: tuple[int, int] | None = None
    for event in events:
        key = (event.time_ns, event.seq)
        if previous is not None and key <= previous:
            raise ValueError(f"event keys are not strictly increasing at {key}")
        previous = key


def bars_to_native(table: pa.Table, *, tick_size: float) -> list[NativeBar]:
    """Convert a validated BAR_SCHEMA table to ordered integer-tick bars.

    Args:
        table: Normalized bar table with exactly the BAR_SCHEMA layout.
        tick_size: Price size of one tick; every OHLC value must be a whole number of ticks.

    Returns:
        The bars sorted by ``(time_ns, seq)``.

    Raises:
        ValueError: On a wrong layout, a failing row, several instruments, a non-tick price or a
            repeated ``(time_ns, seq)`` key.
    """
    _check_tick_size(tick_size)
    require_layout(table, BAR_SCHEMA, name="market-event.v1 bar layout")
    problems = validate_bars(table)
    if problems:
        raise ValueError(f"bar table has {len(problems)} problem(s), first: {problems[0]}")
    _check_single_instrument(table)
    time_ns = _as_ns(table, "event_time")
    seq = _as_ns(table, "source_sequence")
    _check_sequence(seq)
    close_ns = _as_ns(table, "close_time")
    ohlc = {
        name: _ticks(_column(table, name), tick_size, name)
        for name in ("open", "high", "low", "close")
    }
    bars = [
        NativeBar(
            time_ns=int(time_ns[i]),
            seq=int(seq[i]),
            close_time_ns=int(close_ns[i]),
            open=int(ohlc["open"][i]),
            high=int(ohlc["high"][i]),
            low=int(ohlc["low"][i]),
            close=int(ohlc["close"][i]),
        )
        for i in range(table.num_rows)
    ]
    bars.sort(key=lambda bar: (bar.time_ns, bar.seq))
    _check_strictly_increasing(bars)
    return bars


def quotes_to_native(table: pa.Table, *, tick_size: float) -> list[NativeQuote]:
    """Convert a validated QUOTE_SCHEMA table to ordered integer-tick quotes.

    A one-sided quote (a null bid or ask) is refused: the native quote event needs both sides.

    Args:
        table: Normalized quote table with exactly the QUOTE_SCHEMA layout.
        tick_size: Price size of one tick; every bid and ask must be a whole number of ticks.

    Returns:
        The quotes sorted by ``(time_ns, seq)``.

    Raises:
        ValueError: On a wrong layout, a failing row, several instruments, a one-sided quote, a
            non-tick price or a repeated ``(time_ns, seq)`` key.
    """
    _check_tick_size(tick_size)
    require_layout(table, QUOTE_SCHEMA, name="quote layout")
    problems = validate_quotes(table)
    if problems:
        raise ValueError(f"quote table has {len(problems)} problem(s), first: {problems[0]}")
    if table.column("bid").null_count or table.column("ask").null_count:
        raise ValueError("one-sided quotes cannot be converted to native quote events")
    _check_single_instrument(table)
    time_ns = _as_ns(table, "event_time")
    seq = _as_ns(table, "source_sequence")
    _check_sequence(seq)
    bid = _ticks(_column(table, "bid"), tick_size, "bid")
    ask = _ticks(_column(table, "ask"), tick_size, "ask")
    quotes = [
        NativeQuote(time_ns=int(time_ns[i]), seq=int(seq[i]), bid=int(bid[i]), ask=int(ask[i]))
        for i in range(table.num_rows)
    ]
    quotes.sort(key=lambda quote: (quote.time_ns, quote.seq))
    _check_strictly_increasing(quotes)
    return quotes


class _TapeSource:
    """Pull cursor over a list of converted events, shared by the file sources."""

    def __init__(self, events: Sequence[NativeEvent]) -> None:
        """Hold the converted events in engine order, with the cursor at the first one.

        Args:
            events: Converted events in engine order.
        """
        self._events = list(events)
        self._next = 0

    def next_event(self) -> NativeEvent | None:
        """Return the next event in engine order.

        Returns:
            The next event, or ``None`` when the source is exhausted.
        """
        if self._next >= len(self._events):
            return None
        event = self._events[self._next]
        self._next += 1
        return event

    def __len__(self) -> int:
        """Return the number of events the source holds, consumed or not.

        Returns:
            The total number of events.
        """
        return len(self._events)


class ArrowParquetEventSource(_TapeSource):
    """Events from one local Parquet file in the BAR_SCHEMA or QUOTE_SCHEMA layout.

    The file is read whole with PyArrow, then checked by the same validators the market-data
    readers use. The schema layout is detected from the file, never assumed.
    """

    def __init__(self, path: str | Path, *, tick_size: float) -> None:
        """Read the Parquet file and convert it to native events.

        Args:
            path: Local Parquet file in the bar or quote layout.
            tick_size: Price size of one tick.

        Raises:
            ValueError: If the file is in neither layout or fails validation.
        """
        table = pq.read_table(Path(path))
        events = _events_from_table(table, tick_size=tick_size)
        super().__init__(events)


class Mt5CsvBarSource(_TapeSource):
    """Bars from one MT5 chart export (tab separated, Helsinki wall-clock labels).

    Rows whose local time is ambiguous (DST fall-back) or nonexistent (DST spring-forward) are not
    converted. They are listed on :attr:`problems` with their row index in the file.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        instrument_id: str,
        timeframe: str,
        tick_size: float,
        source_id: str = "mt5-export",
    ) -> None:
        """Read the MT5 export and convert its convertible rows to native bars.

        Args:
            path: Local MT5 chart export, tab separated.
            instrument_id: Instrument identifier written into every bar.
            timeframe: Bar timeframe label.
            tick_size: Price size of one tick.
            source_id: Source label recorded with the bars.

        Raises:
            ValueError: If a converted bar fails validation or is not a whole number of ticks.
        """
        frame = read_mt5_export(path)
        table, problems = mt5_export_to_bars(
            frame, instrument_id=instrument_id, timeframe=timeframe, source_id=source_id
        )
        self.problems: list[RowProblem] = problems
        super().__init__(bars_to_native(table, tick_size=tick_size))


def read_mt5_export(path: str | Path) -> pd.DataFrame:
    """Read an MT5 chart export as strings with the ``<``/``>`` header markers removed.

    Args:
        path: Local MT5 chart export, tab separated.

    Returns:
        The export as a frame of string columns with cleaned header names.
    """
    return pd.read_csv(Path(path), sep="\t", dtype=str).rename(
        columns=lambda name: name.strip().strip("<>")
    )


def _events_from_table(table: pa.Table, *, tick_size: float) -> Sequence[NativeEvent]:
    """Dispatch a table to the bar or quote converter by its physical layout.

    Args:
        table: Table read from a Parquet file.
        tick_size: Price size of one tick.

    Returns:
        The converted events in engine order.

    Raises:
        ValueError: If the table is neither the bar layout nor the quote layout.
    """
    if table.schema.equals(BAR_SCHEMA):
        return bars_to_native(table, tick_size=tick_size)
    if table.schema.equals(QUOTE_SCHEMA):
        return quotes_to_native(table, tick_size=tick_size)
    raise ValueError(
        "parquet file is neither the bar layout nor the quote layout; "
        "normalized-event files need a bar or quote projection first"
    )


__all__ = [
    "ArrowParquetEventSource",
    "Mt5CsvBarSource",
    "NativeBar",
    "NativeEvent",
    "NativeQuote",
    "bars_to_native",
    "quotes_to_native",
    "read_mt5_export",
]


def feed_source_into_engine(engine: Any, source: _TapeSource) -> int:
    """Feed every event of a pull source into a native execution engine (NATIVE-EXECUTION binding feed).

    Bars go to ``process_bar`` and quotes to ``process_quote`` of the PyO3 ``ExecutionEngine``.
    The engine is not finished here; the caller calls ``finish`` after the last event.

    Args:
        engine: A ``qrl_native`` ``ExecutionEngine`` (or any object with the same methods).
        source: A pull source (``ArrowParquetEventSource``, ``Mt5CsvBarSource`` or a tape).

    Returns:
        The number of events fed.
    """
    fed = 0
    while (event := source.next_event()) is not None:
        if isinstance(event, NativeBar):
            engine.process_bar(
                event.time_ns,
                event.seq,
                event.close_time_ns,
                event.open,
                event.high,
                event.low,
                event.close,
                None,
            )
        else:
            engine.process_quote(event.time_ns, event.seq, event.bid, event.ask)
        fed += 1
    return fed
