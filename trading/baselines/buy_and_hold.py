"""Buy-and-hold baseline strategy."""

from __future__ import annotations

import pandas as pd


def buy_and_hold_returns(bars: pd.DataFrame) -> pd.Series:
    """Return the growth of one unit held long over every bar.

    The first bar's return is set to zero, so the curve starts at 1.0.

    Args:
        bars: Bar DataFrame with a ``close`` column.

    Returns:
        Series on the ``bars`` index: cumulative product of ``1 + close.pct_change()``.
    """
    close = bars["close"]
    returns = close.pct_change().fillna(0.0)
    equity = (1 + returns).cumprod()
    return equity
