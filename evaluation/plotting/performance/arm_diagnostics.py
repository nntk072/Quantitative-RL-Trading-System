"""Per-arm drawdown, daily change, and metrics-table figures for comparing training arms."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.data.dataset_profile import plot_quality_table
from evaluation.plotting.shared.figure_output import (
    LABEL_SIZE,
    NOTE_SIZE,
    OKABE_ITO,
    THESIS_RC,
    TICK_SIZE,
    figure_size,
    thesis_style,
)


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fractional drawdown of an equity series from its running peak.

    Args:
        equity: Equity values in time order.

    Returns:
        Drawdown per point: zero at a new peak, negative below it.
    """
    values = equity.astype(float)
    return values / values.cummax() - 1.0


@thesis_style
def plot_drawdown_by_arm(equities: Mapping[str, pd.Series], *, title: str) -> Figure:
    """Drawdown from running peak, one line per arm.

    Args:
        equities: Equity series keyed by arm label.
        title: Panel title.

    Returns:
        The figure.
    """
    with plt.rc_context(THESIS_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.2, 4.2))
        for index, (label, equity) in enumerate(equities.items()):
            ax.plot(
                equity.index,
                drawdown_series(equity).to_numpy(),
                color=OKABE_ITO[index % 8],
                label=label,
            )
        ax.set_ylabel("drawdown from running peak")
        ax.set_title(title)
        ax.legend(fontsize=NOTE_SIZE)
        fig.autofmt_xdate()
    return fig


@thesis_style
def plot_daily_change_by_arm(equities: Mapping[str, pd.Series], *, title: str) -> Figure:
    """Daily change of each arm's equity, one panel per arm on shared axes.

    Args:
        equities: Equity series keyed by arm label.
        title: Figure title.

    Returns:
        The figure.
    """
    with plt.rc_context(THESIS_RC):
        fig, axes = plt.subplots(
            len(equities),
            1,
            figsize=figure_size(8.4, 2.7 * len(equities)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for ax, (label, equity) in zip(axes[:, 0], equities.items(), strict=True):
            daily = equity.resample("D").last().dropna().diff().dropna()
            ax.bar(daily.index, daily.to_numpy(), width=0.9, color=OKABE_ITO[0], alpha=0.8)
            ax.axhline(0.0, color="#777777", linewidth=0.8)
            ax.set_ylabel("daily change")
            ax.set_title(label, fontsize=TICK_SIZE)
        fig.suptitle(title, fontsize=LABEL_SIZE)
        fig.autofmt_xdate()
    return fig


@thesis_style
def arm_summary_table(
    records: Mapping[str, Mapping[str, object]],
    *,
    title: str,
) -> Figure:
    """Metrics table with one column per arm and one row per metric.

    Args:
        records: Arm name to a mapping of metric name to value.
        title: Figure title.

    Returns:
        Rendered table figure.
    """
    table = pd.DataFrame(records)
    return plot_quality_table(table.astype(object), title=title)
