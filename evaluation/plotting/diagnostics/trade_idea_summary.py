"""Trade-idea summary figures: decision counts, net R by group, bootstrap means, baselines.

Functions take prepared frames and series. Net R uses the framework convention in
``evaluation.trade_ideas.gate.net_r``; the random baseline is built with the same convention
so the comparison is like for like.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    DENSE_SIZE,
    FIGURE_RC,
    LABEL_SIZE,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
)
from evaluation.plotting.shared.labels import display_label
from evaluation.trade_ideas.gate import net_r


def baseline_net_r(
    frame: pd.DataFrame,
    *,
    gross_col: str,
    stop_col: str,
    cost_col: str,
    multiplier: float = 1.0,
) -> pd.Series:
    """Net R of a baseline gross-R column under the framework's cost convention.

    Args:
        frame: Trade rows.
        gross_col: Column with gross R per trade.
        stop_col: Column with the stop distance in points.
        cost_col: Column with the cost in points.
        multiplier: Multiple of the cost to charge.

    Returns:
        Net R per trade.
    """
    return net_r(frame[gross_col], frame[stop_col], frame[cost_col], multiplier)


@figure_style
def plot_setup_counts(
    frame: pd.DataFrame,
    *,
    row_col: str,
    col_col: str,
    row_order: Sequence[str],
    col_order: Sequence[str],
    title: str,
) -> Figure:
    """Heatmap of decision counts for two categorical columns, in the given order.

    Args:
        frame: Trade rows.
        row_col: Column that defines the rows.
        col_col: Column that defines the columns.
        row_order: Row labels in display order.
        col_order: Column labels in display order.
        title: Figure title.

    Returns:
        The figure.
    """
    counts = (
        frame.groupby([row_col, col_col])
        .size()
        .unstack(fill_value=0)
        .reindex(index=list(row_order), columns=list(col_order), fill_value=0)
    )
    values = counts.to_numpy()
    top = float(values.max()) if values.size else 0.0
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(9.2, 3.8))
        image = ax.imshow(values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(counts.shape[1]), [display_label(str(c)) for c in counts.columns])
        ax.set_yticks(range(counts.shape[0]), [display_label(str(r)) for r in counts.index])
        for (i, j), value in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=DENSE_SIZE,
                color="white" if value > 0.55 * top else "black",
            )
        fig.colorbar(image, ax=ax, label="Decisions")
        ax.set_title(title)
    return fig


@figure_style
def plot_net_r_by_group(
    panels: Mapping[str, pd.DataFrame],
    *,
    group_col: str,
    value_col: str,
    order: Sequence[str],
    title: str,
) -> Figure:
    """Box plots of a value per group, one panel per named frame, sharing the y axis.

    Outliers are hidden; whiskers follow matplotlib's default. A zero line marks break-even.

    Args:
        panels: Mapping from panel label to trade table.
        group_col: Column that defines the groups.
        value_col: Column with net R per trade.
        order: Group labels in display order.
        title: Figure title.

    Returns:
        The figure.
    """
    with plt.rc_context(FIGURE_RC):
        fig, axes = plt.subplots(
            1, len(panels), figsize=figure_size(5.8 * len(panels), 4.4), sharey=True, squeeze=False
        )
        for ax, (name, frame) in zip(axes[0], panels.items(), strict=True):
            data = [frame.loc[frame[group_col] == g, value_col].dropna().to_numpy() for g in order]
            ax.boxplot(
                data, tick_labels=[display_label(str(group)) for group in order], showfliers=False
            )
            ax.axhline(0.0, color="#777777", linewidth=0.8)
            ax.set_title(display_label(name))
            ax.tick_params(axis="x", rotation=25)
        axes[0][0].set_ylabel(value_col)
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig


@figure_style
def plot_bootstrap_means(table: pd.DataFrame, *, title: str, xlabel: str) -> Figure:
    """Group means with bootstrap intervals (``group``, ``n``, ``mean``, ``lo``, ``hi``).

    Args:
        table: One row per group, with group, n, mean, lo and hi columns.
        title: Figure title.
        xlabel: X-axis label.

    Returns:
        The figure.
    """
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(7.4, 3.9))
        y = np.arange(len(table))
        ax.errorbar(
            table["mean"],
            y,
            xerr=[table["mean"] - table["lo"], table["hi"] - table["mean"]],
            fmt="o",
            color=OKABE_ITO[0],
            ecolor=OKABE_ITO[5],
            capsize=3,
        )
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ax.set_yticks(
            y,
            [
                f"{display_label(str(g))} (n={n:,})"
                for g, n in zip(table["group"], table["n"], strict=True)
            ],
        )
        ax.set_xlabel(xlabel)
        ax.set_title(title)
    return fig


@figure_style
def plot_cumulative_vs_baseline(
    times: pd.Series,
    strategy: pd.Series,
    baseline: pd.Series,
    *,
    title: str,
    strategy_label: str,
    baseline_label: str,
) -> Figure:
    """Cumulative sums of a strategy and a baseline, both in time order.

    ``times``, ``strategy`` and ``baseline`` must be aligned element-wise; rows are sorted
    by time before summing, so the caller does not need to sort.

    Args:
        times: Timestamps of the trades.
        strategy: Per-trade R of the strategy, aligned with times.
        baseline: Per-trade R of the baseline, aligned with times.
        title: Figure title.
        strategy_label: Legend label for the strategy.
        baseline_label: Legend label for the baseline.

    Returns:
        The figure.
    """
    order = np.argsort(times.to_numpy(), kind="stable")
    stamps = times.to_numpy()[order]
    cum_strategy = np.cumsum(strategy.to_numpy(dtype=float)[order])
    cum_baseline = np.cumsum(baseline.to_numpy(dtype=float)[order])
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.2, 4.4))
        ax.plot(stamps, cum_strategy, color=OKABE_ITO[0], label=strategy_label)
        ax.plot(stamps, cum_baseline, color=OKABE_ITO[3], linestyle="--", label=baseline_label)
        ax.axhline(0.0, color="#777777", linewidth=0.8, label="no trades")
        ax.set_ylabel("cumulative net R")
        ax.set_title(title)
        ax.legend(fontsize=NOTE_SIZE)
        fig.autofmt_xdate()
    return fig


@figure_style
def plot_cell_sizes(
    cells: pd.DataFrame, *, min_cell_n: int, title: str, count_col: str = "n"
) -> Figure:
    """Histogram of cell trade counts with the minimum-size threshold marked.

    Args:
        cells: One row per cell, with a count column.
        min_cell_n: Smallest count for a cell to count as eligible.
        title: Figure title.
        count_col: Column with the number of trades per cell.

    Returns:
        The figure.
    """
    eligible = int((cells[count_col] >= min_cell_n).sum())
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(7.2, 4.0))
        ax.hist(cells[count_col], bins=40, color=OKABE_ITO[5])
        ax.axvline(
            min_cell_n, color=OKABE_ITO[3], linestyle="--", label=f"minimum per cell ({min_cell_n})"
        )
        ax.set_xlabel("trades per cell")
        ax.set_ylabel("Cells")
        ax.set_title(f"{title}: {eligible} of {len(cells)} cells meet the minimum")
        ax.legend(fontsize=NOTE_SIZE)
    return fig


@figure_style
def plot_labelled_values(
    table: pd.DataFrame,
    *,
    label_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    reference: float | None = None,
    reference_label: str = "reference",
    horizontal: bool = False,
) -> Figure:
    """Bar chart of labelled values with an optional dashed reference line.

    Args:
        table: One row per bar.
        label_col: Column holding the bar labels.
        value_col: Column holding the bar values.
        title: Panel title.
        ylabel: Label of the value axis (y when vertical, x when horizontal).
        reference: Optional value drawn as a dashed reference line.
        reference_label: Legend text for the reference line.
        horizontal: Draw bars left to right with labels down the side. Use it for
            many or long labels, which would otherwise crowd a vertical axis.

    Returns:
        The figure.
    """
    with plt.rc_context(FIGURE_RC):
        labels = [display_label(str(value)) for value in table[label_col]]
        values = table[value_col].to_numpy(dtype=float)
        colours = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(len(table))]
        if horizontal:
            fig, ax = plt.subplots(figsize=figure_size(8.0, 1.2 + 0.32 * len(table)))
            ax.barh(labels, values, color=colours)
            ax.invert_yaxis()
            if reference is not None:
                ax.axvline(
                    reference, color="#777777", linestyle="--", linewidth=0.9, label=reference_label
                )
                ax.legend(fontsize=NOTE_SIZE, loc="lower right")
            ax.axvline(0.0, color="#777777", linewidth=0.8)
            ax.set_xlabel(ylabel)
        else:
            fig, ax = plt.subplots(figsize=figure_size(max(7.0, 0.45 * len(table) + 2.0), 4.2))
            ax.bar(labels, values, color=colours)
            ax.tick_params(axis="x", labelrotation=35)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
            if reference is not None:
                ax.axhline(
                    reference, color="#777777", linestyle="--", linewidth=0.9, label=reference_label
                )
                ax.legend(fontsize=NOTE_SIZE, loc="upper right")
            ax.axhline(0.0, color="#777777", linewidth=0.8)
            ax.set_ylabel(ylabel)
        ax.set_title(title)
    return fig
