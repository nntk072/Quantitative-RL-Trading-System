"""Streaming accumulators for equity, returns, and account sessions.

Each accumulator consumes one chunk at a time and carries the state needed to
continue across a chunk boundary, so the result does not depend on how a
ledger was chunked. Drawdown and bar returns are computed with the same
elementwise operations as the existing definitions and are therefore exact.
Mean and variance use Chan's pairwise merge, which is numerically stable and
agrees with the single-pass NumPy reduction to floating-point rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
from numpy.typing import NDArray

FLOAT_ARRAY = NDArray[np.float64]
PAYOUT_BOUNDARY_TOLERANCE = 1e-9


@dataclass
class RunningMoments:
    """Count, mean, and sum of squared deviations merged across chunks."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    downside_sq_sum: float = 0.0

    def add(self, values: FLOAT_ARRAY) -> None:
        """Merge one chunk of values into the running moments.

        Args:
            values: Finite bar returns for this chunk.
        """
        size = int(values.size)
        if size == 0:
            return
        chunk_mean = float(values.mean())
        chunk_m2 = float(((values - chunk_mean) ** 2).sum())
        total = self.count + size
        delta = chunk_mean - self.mean
        self.mean += delta * size / total
        self.m2 += chunk_m2 + delta * delta * self.count * size / total
        self.count = total
        downside = np.minimum(values, 0.0)
        self.downside_sq_sum += float((downside**2).sum())


@dataclass
class EquityPathAccumulator:
    """Equity curve statistics: bar returns, drawdown, and endpoints.

    Attributes:
        initial_balance: Account balance before the first bar.
        invalid_reason: Why the curve cannot support metrics, or ``None``.
        curve_length: Number of equity observations read.
        last_equity: Final equity observation, when at least one was read.
        max_drawdown: Largest peak-to-trough decline, clipped to ``[0, 1]``.
        returns: Running moments of bar-over-bar returns.
        path_length: Number of points on the path, including the opening balance.
    """

    initial_balance: float
    invalid_reason: str | None = None
    curve_length: int = 0
    last_equity: float | None = None
    max_drawdown: float = 0.0
    returns: RunningMoments = field(default_factory=RunningMoments)
    path_length: int = 0
    _started: bool = False
    _previous: float | None = None
    _peak: float = -math.inf

    def add(self, values: FLOAT_ARRAY) -> None:
        """Consume one chunk of end-of-bar equity values.

        Args:
            values: Equity observations for this chunk, in bar order. NaN marks
                a missing value.
        """
        if self.invalid_reason is not None or values.size == 0:
            return
        if not bool(np.all(np.isfinite(values))):
            self.invalid_reason = "equity_missing_or_nonfinite"
            return
        if bool(np.any(values <= 0.0)):
            self.invalid_reason = "equity_nonpositive"
            return
        path = values
        if not self._started:
            self._started = True
            if values[0] != self.initial_balance:
                path = np.concatenate(([self.initial_balance], values))
        sequence = path if self._previous is None else np.concatenate(([self._previous], path))
        returns = sequence[1:] / sequence[:-1] - 1.0
        running_peak = np.maximum(self._peak, np.maximum.accumulate(path))
        drawdown = 1.0 - path / running_peak
        self.max_drawdown = max(self.max_drawdown, float(drawdown.max()))
        self._peak = float(running_peak[-1])
        self.returns.add(returns)
        self._previous = float(path[-1])
        self.path_length += int(path.size)
        self.curve_length += int(values.size)
        self.last_equity = float(values[-1])

    def finalize_drawdown(self) -> float:
        """Return the maximum drawdown clipped to the documented range.

        Returns:
            Largest decline as a fraction in ``[0, 1]``.
        """
        return float(np.clip(self.max_drawdown, 0.0, 1.0))


@dataclass
class SessionGroup:
    """Boundary values of one contiguous session in the account trace.

    Attributes:
        session: Session identifier.
        first_start: Opening session equity from the first row.
        first_payout: Cumulative payouts on the first row.
        last_equity: Equity on the last row.
        last_payout: Cumulative payouts on the last row.
    """

    session: int
    first_start: float
    first_payout: float
    last_equity: float
    last_payout: float


@dataclass
class AccountTraceAccumulator:
    """Session-grouped account snapshots, reduced to per-session boundaries.

    A row with a missing or non-finite field, or a session that reappears after
    another session, makes the whole trace invalid. The result is then
    unavailable, as in the existing definitions, and rows are not partially used.

    Attributes:
        groups: Contiguous session groups in first-seen order.
        positions: Group index by session identifier.
        invalid_reason: Why the trace is unusable, or ``None``.
    """

    groups: list[SessionGroup] = field(default_factory=list)
    positions: dict[int, int] = field(default_factory=dict)
    invalid_reason: str | None = None

    def add(self, batch: pa.RecordBatch) -> None:
        """Consume one batch of account snapshot rows.

        Args:
            batch: Batch with ``session_id``, ``equity``, ``session_start_equity``,
                and ``cumulative_payouts`` columns.
        """
        if self.invalid_reason is not None or batch.num_rows == 0:
            return
        session_column = batch.column("session_id")
        session_missing = np.asarray(session_column.is_null().to_numpy(zero_copy_only=False))
        sessions = np.asarray(
            session_column.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.int64
        )
        equity = float_column(batch, "equity")
        start = float_column(batch, "session_start_equity")
        payout = float_column(batch, "cumulative_payouts")
        bad = session_missing | ~np.isfinite(equity) | ~np.isfinite(start) | ~np.isfinite(payout)
        if bool(bad.any()):
            self.invalid_reason = "account_state_missing_or_nonfinite"
            return
        change = np.flatnonzero(sessions[1:] != sessions[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [sessions.size]))
        for first, last in zip(starts.tolist(), ends.tolist(), strict=True):
            session = int(sessions[first])
            if self.groups and self.groups[-1].session == session:
                group = self.groups[-1]
            else:
                if session in self.positions:
                    self.invalid_reason = "session_rows_not_contiguous"
                    return
                self.positions[session] = len(self.groups)
                group = SessionGroup(
                    session=session,
                    first_start=float(start[first]),
                    first_payout=float(payout[first]),
                    last_equity=float(equity[last - 1]),
                    last_payout=float(payout[last - 1]),
                )
                self.groups.append(group)
                continue
            group.last_equity = float(equity[last - 1])
            group.last_payout = float(payout[last - 1])


def float_column(batch: pa.RecordBatch, name: str) -> NDArray[np.float64]:
    """Return a float column as NumPy with missing values as NaN.

    Args:
        batch: Source batch.
        name: Column name.

    Returns:
        Float64 array; nulls become NaN.
    """
    column: Any = batch.column(name)
    return np.asarray(column.to_numpy(zero_copy_only=False), dtype=np.float64)
