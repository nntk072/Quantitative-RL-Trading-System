"""Net-R expectancy of candidate setups, split into gross edge and execution costs.

One placed order is replayed under several execution-cost scenarios through
:func:`evaluation.candidate_execution.replay_candidate_proposal`:

* ``gross``: mid quotes and no slippage;
* ``spread``: recorded bid/ask and no slippage;
* ``net_<k>``: spread, slippage, and commission scaled by ``k``.

Order levels come from the proposal and do not move with the scenario. Spread
cost is ``gross - spread`` and slippage plus commission cost is
``spread - net_1``, so the decomposition adds up exactly for each order.

R is measured against the risk the environment sizes lots on: fill to stop for
a market order, submitted limit price to stop for a resting limit (see
:func:`order_r`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from evaluation.candidate_execution import replay_candidate_proposal
from evaluation.candidate_outcomes import (
    CandidateConditionalOutcome,
    CandidateOutcomeHorizonMapping,
)
from evaluation.candidate_proposals import CandidateProposal, CandidateProposalGeometry
from market_data.loading.ticks import TickBook
from trading.execution import adverse_tick_fill_quote
from trading.orders import place_strategy_order

CELL_KEYS = ("setup_family", "source_timeframe", "exit_mode", "entry_type")
_MINUTE_NS = 60 * 1_000_000_000


@dataclass(frozen=True, slots=True)
class CostScenario:
    """Execution-cost multipliers applied to one replay of a placed order."""

    name: str
    spread_mult: float
    slippage_mult: float


def cost_scenarios(multipliers: Sequence[float]) -> tuple[CostScenario, ...]:
    """Build the gross, spread-only, and stressed net scenarios.

    Args:
        multipliers: Cost multipliers; ``1.0`` is required.

    Returns:
        ``gross``, ``spread``, then one ``net_<k>`` scenario per multiplier.

    Raises:
        ValueError: If ``1.0`` is missing from ``multipliers``, or any multiplier
            is not a positive finite number.
    """
    values = tuple(float(value) for value in multipliers)
    if 1.0 not in values or any(not math.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError("cost multipliers must be positive, finite, and include 1.0")
    return (
        CostScenario("gross", 0.0, 0.0),
        CostScenario("spread", 1.0, 0.0),
        *(CostScenario(net_name(v), v, v) for v in values),
    )


def net_name(multiplier: float) -> str:
    """Return the scenario name for one cost multiplier.

    Args:
        multiplier: Cost multiplier.

    Returns:
        Name such as ``net_1.5``.
    """
    return f"net_{float(multiplier):g}"


def candidate_geometry(
    strategy: Any,
    candidate: Any,
    entry_price: float,
    feat_row: Any,
    *,
    min_dist: float,
    buffer_pts: float,
    max_tp_distance: float,
    rr_bounds: tuple[float, float],
    target_timeframes: tuple[str, ...],
    price_increment: float,
    target_front_run_pts: float,
) -> CandidateProposalGeometry | None:
    """Return the structural stop and target menus of one setup at one entry price.

    Args:
        strategy: Strategy that selects structural levels.
        candidate: Trade-setup catalog entry.
        entry_price: Proposed entry price.
        feat_row: Causal feature row of the decision bar.
        min_dist: Minimum stop distance.
        buffer_pts: Structural stop buffer.
        max_tp_distance: Largest reachable target distance.
        rr_bounds: Allowed planned reward-to-risk range.
        target_timeframes: Timeframes searched for targets.
        price_increment: Instrument price grid.
        target_front_run_pts: Distance by which targets are pulled in.

    Returns:
        Stop menu, target menu, and the two selected choices, or ``None``.
    """
    geom = place_strategy_order(
        strategy,
        direction=int(candidate.direction),
        entry_price=float(entry_price),
        feat_row=feat_row,
        min_dist=float(min_dist),
        sl_fraction=0.5,
        tp_fraction=0.5,
        exit_mode="structural",
        buffer_pts=float(buffer_pts),
        max_tp_distance=float(max_tp_distance),
        rr_bounds=rr_bounds,
        htf=target_timeframes,
        entry_timeframe_floor=str(candidate.setup_timeframe),
        standard_deviation_timeframes=(
            (str(candidate.setup_timeframe),) if candidate.idea == "standard_deviation" else None
        ),
        allow_multi_tp=False,
        allow_simplex=False,
        target_front_run_pts=float(target_front_run_pts),
        price_increment=float(price_increment),
        trade_setup=candidate,
    )
    if not geom.sl_menu or not geom.tp_menu:
        return None
    if geom.sl_price is None or geom.tp_price is None or not geom.sl_ref or not geom.tp_ref:
        return None
    return (
        tuple((str(k), float(v)) for k, v in geom.sl_menu),
        tuple((str(k), float(v)) for k, v in geom.tp_menu),
        (str(geom.sl_ref), float(geom.sl_price)),
        (str(geom.tp_ref), float(geom.tp_price)),
    )


def _first_reach(
    prices: NDArray[np.float64], level: float, direction: int, start: int = 0
) -> int | None:
    """Find the first quote reaching a level, with the tick engine's one-ULP tolerance.

    Args:
        prices: Quote side to scan.
        level: Price level.
        direction: ``1`` for an upward crossing, ``-1`` for a downward one.
        start: First index to scan.

    Returns:
        Index of the first reaching quote, or ``None``.
    """
    boundary = math.nextafter(float(level), -math.inf if direction == 1 else math.inf)
    tail = prices[start:]
    hits = tail >= boundary if direction == 1 else tail <= boundary
    if not hits.any():
        return None
    return start + int(np.argmax(hits))


@dataclass(frozen=True, slots=True)
class _Window:
    """Scenario quotes covering one order from submission to its latest exit."""

    ts: NDArray[np.int64]
    bid: NDArray[np.float64]
    ask: NDArray[np.float64]


def _window(book: TickBook, start_ns: int, end_ns: int, spread_mult: float) -> _Window:
    """Slice ``[start_ns, end_ns]`` and rescale the spread around the mid.

    Args:
        book: Recorded quotes.
        start_ns: Inclusive start in UTC nanoseconds.
        end_ns: Inclusive end in UTC nanoseconds.
        spread_mult: ``0`` gives mid quotes, ``1`` the recorded spread.

    Returns:
        Scenario quotes.
    """
    i0 = int(np.searchsorted(book._ts, start_ns, side="left"))
    i1 = int(np.searchsorted(book._ts, end_ns, side="right"))
    ts = book._ts[i0:i1]
    bid = np.asarray(book._bid[i0:i1], dtype=np.float64)
    ask = np.asarray(book._ask[i0:i1], dtype=np.float64)
    if spread_mult == 1.0:
        return _Window(ts, bid, ask)
    mid = (bid + ask) / 2.0
    half = (ask - bid) * (spread_mult / 2.0)
    return _Window(ts, mid - half, mid + half)


def replay_scenario(
    proposal: CandidateProposal,
    book: TickBook,
    scenario: CostScenario,
    *,
    observed_until: pd.Timestamp,
    horizon_mapping: CandidateOutcomeHorizonMapping,
    bar_grid: pd.DatetimeIndex,
    session_close: pd.Timestamp | None,
    slippage_points: float,
    commission_per_lot: float,
    contract_size: float,
    max_quote_wait_ms: int,
    execution_seed: int,
) -> CandidateConditionalOutcome:
    """Replay one proposal under one cost scenario through the canonical replay.

    The canonical exit search walks quotes in Python. This function first locates
    the few quotes that can decide the outcome (entry, first protective trigger,
    session-close fill) and passes only those to it.

    Args:
        proposal: Placed candidate order.
        book: Recorded quotes.
        scenario: Cost multipliers.
        observed_until: Last timestamp with quote observations.
        horizon_mapping: Registry-resolved proposal horizon.
        bar_grid: Complete M1 timestamp index used by the mapping.
        session_close: Forced-flat time, or ``None``.
        slippage_points: Configured adverse slippage at multiplier one.
        commission_per_lot: Configured commission at multiplier one.
        contract_size: Units per lot.
        max_quote_wait_ms: Maximum wait for a market-entry quote.
        execution_seed: Execution seed.

    Returns:
        Canonical conditional outcome.
    """
    start = pd.Timestamp(proposal.eligible_action_fill_time or proposal.valid_from)
    exit_horizon = pd.Timestamp(horizon_mapping.cutoff_at)
    last = exit_horizon if session_close is None else max(exit_horizon, session_close)
    window = _window(book, start.value, last.value, scenario.spread_mult)
    slippage = slippage_points * scenario.slippage_mult
    keep: list[int] = []
    n = len(window.ts)
    if n:
        direction = int(proposal.direction)
        entry_index: int | None = 0
        if proposal.entry_type == "limit":
            side = window.ask if direction == 1 else window.bid
            entry_index = _first_reach(side, float(proposal.proposed_entry_price), -direction)
        if entry_index is not None:
            keep.append(entry_index)
            exit_side = window.bid if direction == 1 else window.ask
            first_exit = int(np.searchsorted(window.ts, window.ts[entry_index], side="left"))
            stops = dict(proposal.permissible_stop_choices)
            targets = dict(proposal.permissible_target_choices)
            assert proposal.selected_stop_choice and proposal.selected_target_choice
            for level, crossing in (
                (stops[proposal.selected_stop_choice[0]], -direction),
                (targets[proposal.selected_target_choice[0]], direction),
            ):
                hit = _first_reach(exit_side, level, crossing, first_exit)
                if hit is not None:
                    keep.append(hit)
        if session_close is not None:
            close_index = int(
                np.searchsorted(window.ts, session_close.value - _MINUTE_NS, side="left")
            )
            if close_index < n:
                keep.append(close_index)
    index = np.unique(np.asarray(keep, dtype=np.int64))
    pruned = TickBook(window.ts[index], window.bid[index], window.ask[index])
    assert proposal.selected_stop_choice and proposal.selected_target_choice
    return replay_candidate_proposal(
        proposal,
        pruned,
        stop_choice=proposal.selected_stop_choice[0],
        target_choice=proposal.selected_target_choice[0],
        observed_until=observed_until,
        horizon_mapping=horizon_mapping,
        bar_grid=bar_grid,
        session_close_time=session_close,
        max_quote_wait_ms=max_quote_wait_ms,
        tick_fill_slippage_points=slippage,
        commission_per_lot=commission_per_lot * scenario.slippage_mult,
        contract_size=contract_size,
        execution_seed=execution_seed,
    )


def order_r(proposal: CandidateProposal, outcome: CandidateConditionalOutcome) -> float | None:
    """Net R of a replayed order in units of the risk its size was set on.

    The canonical replay divides by fill-to-stop distance. A resting limit is
    sized at submission, and a fill that gaps close to the stop would otherwise
    turn one price unit into an arbitrarily large R.

    Args:
        proposal: Replayed order.
        outcome: Its canonical outcome.

    Returns:
        Net R, or ``None`` when the order has no resolved exit.
    """
    if outcome.net_r is None or proposal.entry_type != "limit":
        return outcome.net_r
    assert outcome.fill_price is not None and proposal.selected_stop_choice is not None
    stop = float(dict(proposal.permissible_stop_choices)[proposal.selected_stop_choice[0]])
    planned = abs(float(proposal.proposed_entry_price) - stop)
    return float(outcome.net_r) * abs(float(outcome.fill_price) - stop) / planned


@dataclass(frozen=True, slots=True)
class SessionBars:
    """M1 bars of one session, used by the EMA runner exit."""

    start_ns: NDArray[np.int64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    ema: NDArray[np.float64]


def ema_runner_net_r(
    proposal: CandidateProposal,
    bracket: CandidateConditionalOutcome,
    book: TickBook,
    bars: SessionBars,
    scenario: CostScenario,
    *,
    runner_fraction: float,
    session_close: pd.Timestamp,
    slippage_points: float,
    commission_per_lot: float,
    contract_size: float,
) -> float | None:
    """Net R of the EMA-21 runner policy, given the structural bracket outcome.

    Mirrors ``simulation.environment.exits.ema``: the runner stays open only
    after the structural target fills, keeps the original stop, and leaves on the
    first M1 close beyond the EMA once price has travelled 1R. Otherwise it exits
    with the rest of the position.

    Args:
        proposal: Placed candidate order.
        bracket: Resolved structural outcome of the same order and scenario.
        book: Recorded quotes.
        bars: M1 bars of the entry session.
        scenario: Cost multipliers used for ``bracket``.
        runner_fraction: Position fraction left for the EMA exit.
        session_close: Forced-flat time.
        slippage_points: Configured adverse slippage at multiplier one.
        commission_per_lot: Configured commission at multiplier one.
        contract_size: Units per lot.

    Returns:
        Size-weighted net R, or ``None`` when the bracket is unresolved or the
        runner has no executable exit quote.
    """
    bracket_r = order_r(proposal, bracket)
    if bracket.status != "filled_resolved" or bracket_r is None:
        return None
    if bracket.exit_reason != "tp":
        return float(bracket_r)
    assert bracket.exit_time is not None and bracket.fill_price is not None
    assert proposal.selected_stop_choice is not None
    direction = int(proposal.direction)
    entry = float(bracket.fill_price)
    stop = float(dict(proposal.permissible_stop_choices)[proposal.selected_stop_choice[0]])
    risk = abs(entry - stop)
    tp_ns = pd.Timestamp(bracket.exit_time).value

    first = max(int(np.searchsorted(bars.start_ns, tp_ns, side="right")) - 1, 0)
    extreme = bars.high[first:] if direction == 1 else bars.low[first:]
    travelled = np.maximum.accumulate(direction * (extreme - entry))
    close = bars.close[first:]
    ema = bars.ema[first:]
    with np.errstate(invalid="ignore"):
        leave = (travelled + 1e-12 >= risk) & (direction * (close - ema) < 0.0)
    submit_ns = session_close.value - _MINUTE_NS
    if leave.any():
        submit_ns = min(submit_ns, int(bars.start_ns[first + int(np.argmax(leave))]) + _MINUTE_NS)
    submit_ns = max(submit_ns, tp_ns)

    window = _window(book, tp_ns, session_close.value, scenario.spread_mult)
    if not len(window.ts):
        return None
    side = window.bid if direction == 1 else window.ask
    market = int(np.searchsorted(window.ts, submit_ns, side="left"))
    stopped = _first_reach(side, stop, -direction)
    index = stopped if stopped is not None and stopped <= market else market
    if index >= len(window.ts):
        return None
    adjusted = adverse_tick_fill_quote(
        (float(window.bid[index]), float(window.ask[index])),
        direction,
        slippage_points * scenario.slippage_mult,
        opening=False,
    )
    price = adjusted[0] if direction == 1 else adjusted[1]
    commission = commission_per_lot * scenario.slippage_mult
    unit = (
        abs(float(proposal.proposed_entry_price) - stop) if proposal.entry_type == "limit" else risk
    )
    runner = direction * (price - entry) / unit - 2.0 * commission / (contract_size * unit)
    return float((1.0 - runner_fraction) * bracket_r + runner_fraction * runner)


def limit_proposal(proposal: CandidateProposal, expires_at: str) -> CandidateProposal:
    """Give a resting limit its own lifetime.

    Args:
        proposal: Limit proposal built alongside the market proposal.
        expires_at: Order expiry.

    Returns:
        Proposal with the new expiry.
    """
    return replace(
        proposal,
        expires_at=expires_at,
        max_wait_seconds=(
            pd.Timestamp(expires_at) - pd.Timestamp(proposal.valid_from)
        ).total_seconds(),
    )


def aggregate_cells(
    orders: pd.DataFrame,
    multipliers: Sequence[float],
    *,
    keys: Sequence[str] = CELL_KEYS,
) -> pd.DataFrame:
    """Aggregate per-order replays into expectancy cells.

    Each row of ``orders`` is one order under one exit mode, with ``session``,
    ``status`` (net one-times replay), ``gross_r``, ``spread_r`` and
    ``net_<k>_r`` columns. The gross/spread/slippage split uses orders resolved
    in all three of those replays, so it adds up exactly.

    Args:
        orders: Per-order replay table.
        multipliers: Cost multipliers present as columns.
        keys: Grouping columns.

    Returns:
        One row per cell with counts, mean R components, and a session-clustered
        standard error of one-times net R.
    """
    rows: list[dict[str, Any]] = []
    base = f"{net_name(1.0)}_r"
    for cell, group in orders.groupby(list(keys), sort=True, observed=True):
        values = cell if isinstance(cell, tuple) else (cell,)
        row: dict[str, Any] = dict(zip(keys, values, strict=True))
        filled = group.dropna(subset=["gross_r", "spread_r", base])
        n = len(filled)
        row["n_orders"] = len(group)
        row["n"] = n
        row["n_unfilled"] = int((group["status"] == "unfilled_expired").sum())
        row["n_unresolved"] = int(
            (~group["status"].isin(["filled_resolved", "unfilled_expired"])).sum()
        )
        row["n_sessions"] = int(filled["session"].nunique())
        gross = filled["gross_r"].mean() if n else np.nan
        spread = filled["spread_r"].mean() if n else np.nan
        net = filled[base].mean() if n else np.nan
        row["gross_r"] = gross
        row["spread_cost_r"] = gross - spread
        row["slippage_cost_r"] = spread - net
        row["net_r"] = net
        row["median_net_r"] = filled[base].median() if n else np.nan
        row["win_rate"] = (filled[base] > 0).mean() if n else np.nan
        for multiplier in multipliers:
            if float(multiplier) != 1.0:
                name = net_name(multiplier)
                row[f"{name}_r"] = group[f"{name}_r"].mean()
                row[f"{name}_n"] = int(group[f"{name}_r"].notna().sum())
        sessions = int(row["n_sessions"])
        if sessions > 1:
            residual = (filled[base] - net).groupby(filled["session"]).sum()
            variance = sessions / (sessions - 1) * float((residual**2).sum()) / (n * n)
            row["net_r_se"] = math.sqrt(variance)
        else:
            row["net_r_se"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_expectancy_gate(
    cells: pd.DataFrame,
    *,
    min_cell_n: int,
    stress_multiplier: float,
) -> dict[str, Any]:
    """Pass when one cell is profitable at one-times cost and survives the stress cost.

    Args:
        cells: Output of :func:`aggregate_cells`.
        min_cell_n: Minimum resolved orders per cell, at both cost levels.
        stress_multiplier: Cost multiplier at which mean net R must stay >= 0.

    Returns:
        Verdict, passing cells, cell counts, and the best eligible cell.
    """
    stressed = net_name(stress_multiplier)
    eligible = cells[(cells["n"] >= min_cell_n) & (cells[f"{stressed}_n"] >= min_cell_n)]
    passing = eligible[(eligible["net_r"] > 0.0) & (eligible[f"{stressed}_r"] >= 0.0)]
    best = eligible.sort_values("net_r", ascending=False).head(1)
    return {
        "verdict": "PASS" if len(passing) else "FAIL",
        "min_cell_n": int(min_cell_n),
        "stress_multiplier": float(stress_multiplier),
        "n_cells": int(len(cells)),
        "n_eligible_cells": int(len(eligible)),
        "passing_cells": passing.to_dict(orient="records"),
        "best_eligible_cell": best.to_dict(orient="records")[0] if len(best) else None,
    }


__all__ = [
    "CELL_KEYS",
    "CostScenario",
    "SessionBars",
    "aggregate_cells",
    "candidate_geometry",
    "cost_scenarios",
    "ema_runner_net_r",
    "evaluate_expectancy_gate",
    "limit_proposal",
    "net_name",
    "order_r",
    "replay_scenario",
]
