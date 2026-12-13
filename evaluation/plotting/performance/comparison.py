from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import NOTE_SIZE, figure_size, figure_style

from ..order_window import _extend_trade_window as _extend_trade_window
from ..order_window import _extract_window as _extract_window
from ..order_window import _structure_anchors as _structure_anchors
from ..shared.rendering import (
    CLOSE_COLOR,
    EQUITY_COLOR,
    LONG_COLOR,
    SHORT_COLOR,
    _apply_style,
    _save,
)


@figure_style
def plot_baseline_comparison(
    equity_dict: dict[str, pd.Series],
    out_path: Path | str | None = None,
    dpi: int = 150,
) -> Figure:
    """Overlay normalized equity curves for multiple strategies.

    Args:
        equity_dict: Equity series keyed by strategy name.
        out_path: Destination file path. ``None`` skips writing to disk.
        dpi: Resolution of generated plots, in dots per inch.

    Returns:
        Figure with the normalised equity curves of several strategies overlaid.
    """
    _apply_style()
    colors = [EQUITY_COLOR, LONG_COLOR, SHORT_COLOR, CLOSE_COLOR, "#ce93d8", "#80cbc4"]

    fig, ax = plt.subplots(figsize=figure_size(14, 5))
    for (name, eq), col in zip(equity_dict.items(), colors, strict=False):
        normed = eq / eq.iloc[0]
        ax.plot(normed.index, normed.values, label=name, color=col)

    ax.axhline(1.0, color="#555", linewidth=0.7, linestyle=":")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{(x - 1) * 100:.0f}%"))
    ax.xaxis.set_major_formatter(
        mdates.AutoDateFormatter(  # type: ignore[no-untyped-call]
            mdates.AutoDateLocator()  # type: ignore[no-untyped-call]
        )
    )
    fig.autofmt_xdate()
    ax.set_title("Strategy Comparison — Normalized Returns", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return (%)")
    ax.legend(fontsize=NOTE_SIZE, loc="upper left")
    ax.grid(True)

    if out_path:
        _save(fig, out_path, dpi)
    return fig
