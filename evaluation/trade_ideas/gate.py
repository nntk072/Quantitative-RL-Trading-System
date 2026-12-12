"""Cell expectancy gate on tick-costed trades (plan G0).

A cell is one stop rule x setup family x source timeframe x direction. Refused entries (raw spread
plus adverse move above the slippage cap) and trades without a tick quote are left out. The pass rule
is the candidate gate, ``evaluate_expectancy_gate``: at least ``min_cell_n`` trades, mean net R above
0 at 1x cost and at or above 0 at the stress cost.

Net R per trade: (gross points - k * cost) / (stop + k * cost / 2), the ``net_tick`` convention of
``evaluation.trade_ideas.costs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from evaluation.candidate_expectancy import evaluate_expectancy_gate, net_name

CELL_KEYS = ("rule", "setup_family", "source_timeframe", "direction")


def net_r(
    near_gross: pd.Series, stop_points: pd.Series, cost: pd.Series, multiplier: float
) -> pd.Series:
    """Net R after ``multiplier`` times the tick-quote cost.

    Args:
        near_gross: Gross R per trade at the near target.
        stop_points: Stop distance in points.
        cost: Tick-quote cost in points.
        multiplier: Multiple of the cost to charge.

    Returns:
        Net R per trade.
    """
    scaled = multiplier * cost
    return (near_gross * stop_points - scaled) / (stop_points + scaled / 2.0)


def cell_gate(
    tick_costs: Mapping[str, pd.DataFrame],
    *,
    year: int,
    max_entry_points: float,
    min_cell_n: int,
    stress_multiplier: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Expectancy cells and the gate verdict for the trades of one year.

    Args:
        tick_costs: Tick-cost tables by stop-rule name (output of the costs stage).
        year: Calendar year of the trades to keep (the train year).
        max_entry_points: Slippage cap; an entry whose raw spread plus adverse move exceeds it is refused.
        min_cell_n: Minimum trades per cell at both cost levels.
        stress_multiplier: Cost multiple at which mean net R must stay at or above 0.

    Returns:
        The cell table (one row per cell, with ``pass`` set) and the verdict from
        ``evaluate_expectancy_gate``.
    """
    frames = []
    for rule, table in tick_costs.items():
        keep = (
            (table["year"] == year)
            & table["cost"].notna()
            & table["missing"].isna()
            & (table["entry_raw"] <= max_entry_points)
        )
        frames.append(table.loc[keep].assign(rule=rule))
    trades = pd.concat(frames, ignore_index=True)
    stressed = net_name(stress_multiplier)
    trades = trades.assign(
        net_1x_r=net_r(trades.near_gross, trades.stop_points, trades.cost, 1.0),
        stressed_r=net_r(trades.near_gross, trades.stop_points, trades.cost, stress_multiplier),
    )
    cells = (
        trades.groupby(list(CELL_KEYS))
        .agg(
            n=("net_1x_r", "size"),
            net_r=("net_1x_r", "mean"),
            stressed=("stressed_r", "mean"),
            cost=("cost", "mean"),
            stop=("stop_points", "mean"),
        )
        .reset_index()
        .rename(columns={"stressed": f"{stressed}_r"})
    )
    cells[f"{stressed}_n"] = cells["n"]
    verdict = evaluate_expectancy_gate(
        cells, min_cell_n=min_cell_n, stress_multiplier=stress_multiplier
    )
    passing = pd.MultiIndex.from_frame(
        pd.DataFrame(verdict["passing_cells"], columns=list(CELL_KEYS))
    )
    cells["pass"] = pd.MultiIndex.from_frame(cells[list(CELL_KEYS)]).isin(passing)
    return cells, verdict


__all__ = ["CELL_KEYS", "cell_gate", "net_r"]
