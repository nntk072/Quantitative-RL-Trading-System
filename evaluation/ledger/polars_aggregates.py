"""Polars expressions for the ledger's vectorised aggregates, checked against the engine.

Polars is a declared dependency (``pyproject.toml``) and the chosen engine for tested ETL
(``planning/native_modernization/TARGET_STACK.md``), so no new dependency is involved. These
functions compute profit factor, win rate, expectancy and maximum drawdown with Polars expressions.
They follow the engine's conventions: empty trade sets report zeros, a set with no losses reports an
infinite profit factor (NaN with no gains either), and drawdown is clipped to ``[0, 1]``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl


def trade_statistics(pnls: Sequence[float]) -> tuple[float | None, float, float]:
    """Return profit factor, win rate and expectancy of completed-position PnLs.

    Args:
        pnls: PnLs of completed positions.

    Returns:
        Profit factor, win rate and expectancy.
    """
    if not len(pnls):
        return None, 0.0, 0.0
    row = (
        pl.DataFrame({"pnl": pl.Series(list(pnls), dtype=pl.Float64)})
        .select(
            gross_gain=pl.col("pnl").filter(pl.col("pnl") > 0).sum(),
            gross_loss=-pl.col("pnl").filter(pl.col("pnl") < 0).sum(),
            gains=(pl.col("pnl") > 0).sum(),
            count=pl.col("pnl").count(),
            expectancy=pl.col("pnl").mean(),
        )
        .row(0, named=True)
    )
    profit_factor: float | None
    if row["gross_loss"] == 0.0:
        profit_factor = math.inf if row["gains"] else None
    else:
        profit_factor = float(row["gross_gain"] / row["gross_loss"])
    return profit_factor, float(row["gains"] / row["count"]), float(row["expectancy"])


def max_drawdown(equity: Sequence[float], initial_balance: float) -> float:
    """Return the largest peak-to-trough decline of an equity path, clipped to ``[0, 1]``.

    Args:
        equity: End-of-bar equity values, in bar order and strictly positive.
        initial_balance: Balance before the first bar, which starts the peak.

    Returns:
        Largest decline as a fraction in ``[0, 1]``; 0 for an empty path.
    """
    if not len(equity):
        return 0.0
    path = pl.Series([initial_balance, *equity], dtype=pl.Float64)
    drawdown = 1.0 - path / path.cum_max()
    worst = drawdown.max()
    if not isinstance(worst, float | int):
        return 0.0
    return min(max(float(worst), 0.0), 1.0)


__all__ = ["max_drawdown", "trade_statistics"]
