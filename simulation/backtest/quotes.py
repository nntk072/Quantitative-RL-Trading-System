"""Quote and fill helpers used by the event-driven backtester."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from market_data.loading.ticks import (
    TickExecutionUnavailable,
    nearest_tick_execution,
    resolve_tick_execution,
)
from trading.execution import CostModel, protective_level_fill_quote, raw_spread_to_price

if TYPE_CHECKING:
    from market_data.loading.ticks import TickBook


def _bar_spread_price_units(row: pd.Series, cost_model: CostModel) -> float | None:
    """Convert the bar's raw MT5 ``spread`` column (broker points) to price units.

    MT5 CSVs report ``spread`` in integer broker points (for example ``80``), not price
    units, while ``CostModel.bar_quote`` expects price units (for example ``0.6`` for US100),
    so the value is scaled by ``point_size``.

    Args:
        row: Bar row, optionally holding a ``spread`` entry.
        cost_model: Cost model supplying ``point_size``.

    Returns:
        Spread in price units, or ``None`` when the row has no finite ``spread``.
    """
    if "spread" not in row.index or pd.isna(row["spread"]):
        return None
    return raw_spread_to_price(float(row["spread"]), cost_model.point_size)


def _sl_tp_fill_quote(
    direction: int,
    hit_price: float,
    cost_model: CostModel,
) -> tuple[float, float]:
    """Build a fill quote for an intrabar SL/TP hit on the triggering bar.

    The fill price is pinned to the SL/TP level; the opposite side is extended by the model
    spread so that ``Broker.close_position`` can deduct the round-turn spread cost.

    Args:
        direction: Position direction, ``1`` long or ``-1`` short.
        hit_price: Stop or target price that was reached.
        cost_model: Cost model supplying the spread and slippage.

    Returns:
        ``(bid, ask)`` quote for the protective fill.
    """
    return protective_level_fill_quote(direction, hit_price, cost_model)


def _bar_quote(row: pd.Series, cost_model: CostModel) -> tuple[float, float]:
    """Derive ``(bid, ask)`` from a bar row, treating the MT5 close as the bid.

    Args:
        row: Bar row with a ``close`` and optionally a raw ``spread``.
        cost_model: Cost model used to widen the close into a quote.

    Returns:
        ``(bid, ask)`` quote built from the close and the bar spread.
    """
    bar_spread = _bar_spread_price_units(row, cost_model)
    return cost_model.bar_quote(float(row["close"]), bar_spread=bar_spread)


def _fill_quote(
    fill_instant: pd.Timestamp,
    row: pd.Series,
    cost_model: CostModel,
    tickbook: TickBook | None,
) -> tuple[float, float]:
    """Return the fill quote for an order executed at ``fill_instant``.

    ``row`` must be the bar whose time range contains ``fill_instant``; it is the
    bar-quote fallback and the sanity range for tick fills. A ``TickBook`` forward-fills
    quotes across data gaps, which can return a stale tick far from the current candle. If
    the tick quote's mid price falls outside the bar's ``[low, high]`` range widened by a
    spread-sized buffer, the tick is rejected in favour of a bar-based quote. See
    :func:`_fill_quote_event` for the tick-required and randomized-latency paths.

    Args:
        fill_instant: Time at which the order executes.
        row: Bar row containing ``fill_instant``.
        cost_model: Cost model used for the bar-based fallback quote.
        tickbook: Optional tick history; ``None`` uses the bar quote.

    Returns:
        ``(bid, ask)`` quote.
    """
    return _fill_quote_event(fill_instant, row, cost_model, tickbook)[0]


def _fill_quote_event(
    fill_instant: pd.Timestamp,
    row: pd.Series,
    cost_model: CostModel,
    tickbook: TickBook | None,
    *,
    rng: np.random.Generator | None = None,
    randomized_fill_latency_ms: float = 0.0,
    max_tick_quote_wait_ms: int | None = 60_000,
    tick_execution_required: bool = False,
) -> tuple[tuple[float, float], pd.Timestamp, str, dict[str, Any]]:
    """Return an execution quote with its timestamp, source and timing metadata.

    When ``tick_execution_required`` is set or ``randomized_fill_latency_ms`` is positive,
    the quote is the first executable tick after a sampled latency; if none falls within
    ``max_tick_quote_wait_ms`` the nearest tick within that gap is used, and
    ``max_tick_quote_wait_ms=None`` removes the wait cap for forced hard-risk liquidation.
    Otherwise a tick book quote at ``fill_instant`` is used when its mid is within the bar
    range widened by a spread-sized buffer, falling back to the bar-open quote.

    Args:
        fill_instant: Time at which the order executes.
        row: Bar row containing ``fill_instant``.
        cost_model: Cost model used for bar-derived quotes.
        tickbook: Optional tick history.
        rng: Generator used to sample latency; required with tick-only fills.
        randomized_fill_latency_ms: Exclusive upper bound of sampled latency, in ``[0, 30]``.
        max_tick_quote_wait_ms: Longest wait for an executable tick, or ``None`` for no cap.
        tick_execution_required: Require a tick quote instead of falling back to the bar.

    Returns:
        ``((bid, ask), quote_time, source, metadata)`` where ``source`` is ``"tick"`` or
        ``"bar_open"`` and ``metadata`` carries order, arrival and tick times with latency
        for tick fills (empty for bar fills).

    Raises:
        ValueError: If ``randomized_fill_latency_ms`` is outside ``[0, 30]`` or
            ``max_tick_quote_wait_ms`` is not positive.
        TickExecutionUnavailable: If a tick fill is required but the tick book or RNG is
            missing, or no executable tick exists within the wait cap.
    """
    if randomized_fill_latency_ms > 30.0 or randomized_fill_latency_ms < 0.0:
        raise ValueError("randomized_fill_latency_ms must be in [0, 30]")
    if max_tick_quote_wait_ms is not None and max_tick_quote_wait_ms <= 0:
        raise ValueError("max_tick_quote_wait_ms must be positive")
    if tick_execution_required or randomized_fill_latency_ms > 0:
        if tickbook is None or rng is None:
            raise TickExecutionUnavailable("tick-only fills require a TickBook and RNG")
        execution = resolve_tick_execution(
            tickbook,
            fill_instant,
            rng,
            max_latency_ns_exclusive=int(randomized_fill_latency_ms * 1_000_000),
            max_quote_wait_ns=(
                None if max_tick_quote_wait_ms is None else max_tick_quote_wait_ms * 1_000_000
            ),
        )
        if execution is None and max_tick_quote_wait_ms is not None:
            # Forced hard-risk liquidation may wait without a seconds cutoff.
            nearest = nearest_tick_execution(
                tickbook,
                pd.Timestamp(fill_instant),
                max_gap_ns=int(max_tick_quote_wait_ms * 1_000_000),
            )
            if nearest is None:
                wait = (
                    "at or after"
                    if max_tick_quote_wait_ms is None
                    else f"within {max_tick_quote_wait_ms}ms of"
                )
                raise TickExecutionUnavailable(f"no executable tick {wait} {fill_instant}")
            execution = nearest
        if execution is None:
            wait = (
                "at or after"
                if max_tick_quote_wait_ms is None
                else f"within {max_tick_quote_wait_ms}ms of"
            )
            raise TickExecutionUnavailable(f"no executable tick {wait} {fill_instant}")
        return (
            (execution.bid, execution.ask),
            execution.tick_time,
            "tick",
            {
                "order_submission_time": execution.order_time,
                "execution_order_time": execution.order_time,
                "execution_arrival_time": execution.arrival_time,
                "execution_latency_ns": execution.latency_ns,
                "actual_tick_time": execution.tick_time,
                "fill_quote_source": "tick",
            },
        )

    bar_spread = _bar_spread_price_units(row, cost_model)
    if tickbook is not None:
        q = tickbook.quote_at(fill_instant)
        if q is not None:
            bid, ask = q
            mid = (bid + ask) / 2.0
            lo = float(row["low"])
            hi = float(row["high"])
            buffer = max(hi - lo, bar_spread or 0.0, cost_model.spread_points)
            if tick_execution_required or lo - buffer <= mid <= hi + buffer:
                return (
                    q,
                    fill_instant,
                    "tick",
                    {
                        "order_submission_time": fill_instant,
                        "execution_order_time": fill_instant,
                        "execution_arrival_time": fill_instant,
                        "execution_latency_ns": 0,
                        "actual_tick_time": fill_instant,
                        "fill_quote_source": "tick",
                    },
                )
    # In legacy mode, reject outlier ticks and use the candle quote.
    if tick_execution_required:
        raise TickExecutionUnavailable(
            f"no executable tick within {max_tick_quote_wait_ms}ms of {fill_instant}"
        )
    return (
        cost_model.bar_quote(float(row["open"]), bar_spread=bar_spread),
        fill_instant,
        "bar_open",
        {},
    )
