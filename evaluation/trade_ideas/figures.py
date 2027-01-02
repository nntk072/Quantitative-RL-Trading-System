"""Report figures for the trade-idea study: outcomes across timeframes and the expectancy screen.

Inputs are the statistics table (portfolio simulation, one trade open at a time) and the gate
cell table (candidate trades, each priced on its own). Both are produced by the trade-idea report
stages for one year. Figures are vector PDFs. Trades below ``READABLE_TRADES`` are drawn as hollow
markers, which follows the grey rule of the report.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from typing import Any

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.figure import Figure
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (
    Patch,  # noqa: E402
    Rectangle,
)
from numpy.typing import NDArray

IDEA_ORDER = ["po3", "order_block", "fvg_retest", "ifvg_retest", "ifvg_unretested"]
IDEA_LABEL = {
    "po3": "Power of Three",
    "order_block": "Order block",
    "fvg_retest": "FVG retest",
    "ifvg_retest": "IFVG retest",
    "ifvg_unretested": "Unretested IFVG",
}
TF_ORDER = ["M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4"]
READABLE_TRADES = 30
IDEA_COLOURS = ["#1f4e79", "#c0504d", "#4f8f3a", "#8064a2", "#d9822b"]
# Eight timeframes, colour-blind-safe hues, distinct from one another on white.
TIMEFRAME_COLOURS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#882255",
    "#999933",
]


def _footnote(fig: Figure, note: str | None, *, y: float = 0.005, va: str = "bottom") -> None:
    """Print an evidence note at the bottom (or top) edge of a figure, when there is one.

    Args:
        fig: Figure to annotate.
        note: Text to print; ``None`` or an empty string prints nothing.
        y: Height of the note in figure coordinates.
        va: Vertical alignment of the note; ``"bottom"`` or ``"top"``.
    """
    if note:
        fig.text(0.01, y, textwrap.fill(note, 120), fontsize=6.8, color="#555555", va=va)


def plot_timeframe_outcomes(stats: pd.DataFrame, out: Path, *, note: str | None = None) -> Path:
    """Mean net R per trade with its 95% bootstrap range, for each idea across timeframes.

    Args:
        stats: Statistics table with columns ``idea``, ``tf``, ``trades``, ``net``, ``net_low``, ``net_high``
            (the range of net R itself, not the edge over random entries).
        out: Destination PDF.
        note: Optional evidence note printed along the bottom edge.

    Returns:
        The destination path.
    """
    fig, axes = plt.subplots(len(IDEA_ORDER), 1, figsize=(6.0, 7.0), sharex=True, sharey=True)
    base = np.arange(len(TF_ORDER))
    for ax, idea, colour in zip(axes, IDEA_ORDER, IDEA_COLOURS, strict=True):
        rows = stats[stats.idea == idea].set_index("tf").reindex(TF_ORDER).dropna(subset=["net"])
        x = base[[TF_ORDER.index(tf) for tf in rows.index]]
        y = rows.net.to_numpy()
        ax.vlines(x, rows.net_low.to_numpy(), rows.net_high.to_numpy(), colors=colour, lw=1.4)
        readable = rows.trades.to_numpy() >= READABLE_TRADES
        ax.scatter(x[readable], y[readable], s=26, color=colour, zorder=3)
        ax.scatter(
            x[~readable], y[~readable], s=26, facecolors="white", edgecolors=colour, zorder=3
        )
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(IDEA_LABEL[idea], fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(base)
    axes[-1].set_xticklabels(TF_ORDER)
    axes[-1].set_xlim(-0.5, len(TF_ORDER) - 0.5)
    axes[-1].set_xlabel("Timeframe of the idea", fontsize=9)
    fig.supylabel("Mean net R per trade", fontsize=9)
    _footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_exit_mix(stats: pd.DataFrame, out: Path, *, note: str | None = None) -> Path:
    """Share of trades that exit at target, at stop, or at neither, for each idea and timeframe.

    Args:
        stats: Statistics table with columns ``idea``, ``tf``, ``trades``, ``target``, ``stop``, ``close``.
        out: Destination PDF.
        note: Optional evidence note printed along the bottom edge.

    Returns:
        The destination path.
    """
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 8.2), sharey=True)
    flat = axes.ravel()
    for k, idea in enumerate(IDEA_ORDER):
        ax = flat[k]
        rows = stats[stats.idea == idea].set_index("tf").reindex(TF_ORDER).dropna(subset=["trades"])
        rows = rows[rows.trades >= READABLE_TRADES]
        names = list(rows.index)
        x = np.arange(len(names))
        target = rows.target.to_numpy()
        stop = rows.stop.to_numpy()
        close = rows.close.to_numpy()
        ax.bar(x, target, color="#4f8f3a", width=0.7, label="Target")
        ax.bar(x, close, bottom=target, color="#bfbfbf", width=0.7, label="Neither target nor stop")
        ax.bar(x, stop, bottom=target + close, color="#c0504d", width=0.7, label="Stop")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_title(IDEA_LABEL[idea], fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    legend_ax = flat[len(IDEA_ORDER)]
    legend_ax.axis("off")
    handles, labels = flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", fontsize=8, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of trades")
    fig.text(
        0.01,
        0.005,
        f"Portfolio trades only (fewer than {READABLE_TRADES} trades omitted). Shares sum to one.",
        fontsize=7.5,
        color="#444444",
    )
    _footnote(fig, note, y=0.022)
    fig.tight_layout(rect=(0, 0.045 if note else 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_gate_heatmap(
    cells: pd.DataFrame,
    out: Path,
    *,
    min_cell_n: int,
    stress_multiplier: float,
    note: str | None = None,
) -> Path:
    """Expectancy-screen cells: mean net R at the observed cost, by family, direction and timeframe.

    Args:
        cells: Gate cell table with ``setup_family``, ``source_timeframe``, ``direction``, ``n``,
            ``net_r``, ``net_1.5_r``, ``pass``.
        out: Destination PDF.
        min_cell_n: Eligibility threshold; cells below it are greyed.
        stress_multiplier: Stressed cost multiple used by the screen (for the caption and label).
        note: Optional evidence note printed along the bottom edge.

    Returns:
        The destination path.
    """
    stress_col = f"net_{stress_multiplier:g}_r"
    family_order = IDEA_ORDER
    row_keys = [(f, d) for f in family_order for d in (1, -1)]
    grid = np.full((len(row_keys), len(TF_ORDER)), np.nan)
    passed = np.zeros(grid.shape, dtype=bool)
    eligible = np.zeros(grid.shape, dtype=bool)
    for r, (fam, direction) in enumerate(row_keys):
        for c, tf in enumerate(TF_ORDER):
            hit = cells[
                (cells.setup_family == fam)
                & (cells.direction == direction)
                & (cells.source_timeframe == tf)
            ]
            if hit.empty:
                continue
            row = hit.iloc[0]
            grid[r, c] = row.net_r
            eligible[r, c] = row.n >= min_cell_n and row[stress_col] == row[stress_col]
            passed[r, c] = bool(row["pass"])
    limit = 0.3
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    cmap = plt.get_cmap("RdBu")
    for r in range(len(row_keys)):
        for c in range(len(TF_ORDER)):
            if np.isnan(grid[r, c]):
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="#f4f4f4", zorder=1))
                continue
            value = float(np.clip(grid[r, c], -limit, limit))
            if eligible[r, c]:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color=cmap(norm(value)), zorder=1))
            else:
                ax.add_patch(
                    Rectangle(
                        (c - 0.5, r - 0.5),
                        1,
                        1,
                        facecolor="#ececec",
                        edgecolor="#c8c8c8",
                        hatch="///",
                        lw=0,
                        zorder=1,
                    )
                )
            # Strong cell colours need white text to stay legible.
            dark = eligible[r, c] and abs(value) > 0.6 * limit
            text_colour = "white" if dark else "black" if eligible[r, c] else "#666666"
            ax.text(
                c,
                r,
                f"{grid[r, c]:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                weight="bold",
                color=text_colour,
            )
            if passed[r, c]:
                ax.add_patch(
                    Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False, lw=1.8, edgecolor="black", zorder=2
                    )
                )
    ax.set_xlim(-0.5, len(TF_ORDER) - 0.5)
    ax.set_ylim(len(row_keys) - 0.5, -0.5)
    ax.set_xticks(range(len(TF_ORDER)))
    ax.set_xticklabels(TF_ORDER)
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels(
        [f"{IDEA_LABEL[f]}, {'long' if d == 1 else 'short'}" for f, d in row_keys], fontsize=8
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.01,
        0.01,
        f"Mean net R per candidate trade at the observed cost. Hatched: fewer than {min_cell_n} trades. "
        "Boxed: pass the screen.",
        fontsize=7.2,
        color="#444444",
    )
    _footnote(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


OUTCOME_COLOURS = {"target": "#4f8f3a", "close": "#a6a6a6", "stop": "#c0504d"}
RR_BIN_WIDTH = 0.1
RR_BIN_MAX = 3.0


def plot_idea_rr_by_timeframe(
    trades: pd.DataFrame, idea: str, out: Path, *, note: str | None = None
) -> Path:
    """Planned reward-to-risk of one idea's portfolio trades, one panel per timeframe.

    Each panel bins the planned R:R of the taken trades in steps of 0.1 from 1.0 (a target exactly one
    stop away) to 3.0; trades at 3.0 or more fall in the last bin. Bars give the share of that
    timeframe's trades in each bin, split by outcome: target reached, stop hit, or closed at the day
    end. The dashed line marks the median planned R:R.

    Args:
        trades: Taken trades with columns ``setup_family``, ``source_timeframe``, ``real_rr``,
            ``near_won`` and ``near_gross``.
        idea: Idea identifier, one of ``IDEA_ORDER``.
        out: Destination PDF.
        note: Optional evidence note printed along the bottom edge.

    Returns:
        The destination path.
    """
    edges = np.round(np.arange(1.0, RR_BIN_MAX + RR_BIN_WIDTH / 2, RR_BIN_WIDTH), 4)
    centres = edges[:-1] + RR_BIN_WIDTH / 2
    mine = trades[trades.setup_family == idea]
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 4.6), sharex=True, sharey=True)
    for ax, tf in zip(axes.ravel(), TF_ORDER, strict=True):
        t = mine[mine.source_timeframe == tf]
        n = len(t)
        if n:
            rr = np.clip(t.real_rr.to_numpy(float), edges[0], edges[-1] - 1e-9)
            won = t.near_won.to_numpy() > 0
            stopped = (t.near_gross.to_numpy() == -1) & ~won
            masks = {"target": won, "stop": stopped, "close": ~won & ~stopped}
            bottom = np.zeros(len(centres))
            for name in ("target", "close", "stop"):
                hist = np.histogram(rr[masks[name]], bins=edges)[0] / n * 100.0
                ax.bar(
                    centres,
                    hist,
                    width=RR_BIN_WIDTH * 0.9,
                    bottom=bottom,
                    color=OUTCOME_COLOURS[name],
                    linewidth=0,
                )
                bottom += hist
            median = float(np.median(t.real_rr))
            ax.axvline(median, color="black", lw=0.8, ls="--", zorder=4)
            ax.text(
                0.97,
                0.93,
                f"median {median:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.5,
                color="#333333",
            )
        ax.axvline(1.0, color="#777777", lw=0.6)
        title = f"{tf}, n = {n}"
        ax.set_title(
            title, fontsize=7.5, loc="left", color="#222222" if n >= READABLE_TRADES else "#777777"
        )
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.5)
    handles = [
        Patch(color=OUTCOME_COLOURS["target"], label="Target reached"),
        Patch(color=OUTCOME_COLOURS["close"], label="Closed at day end"),
        Patch(color=OUTCOME_COLOURS["stop"], label="Stop hit"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.01, 0.955),
    )
    fig.suptitle(
        f"{IDEA_LABEL[idea]}: planned reward-to-risk by timeframe",
        fontsize=9,
        x=0.01,
        ha="left",
        va="top",
        y=0.985,
    )
    fig.supxlabel(
        "Planned R:R of the nearest target (the 3.0 bar includes all larger values)", fontsize=7.5
    )
    fig.supylabel("Share of the timeframe's trades (%)", fontsize=7.5)
    _footnote(fig, note)
    fig.tight_layout(rect=(0.02, 0.07, 1, 0.9))
    fig.savefig(out)
    plt.close(fig)
    return out


def _total_curve(trades: pd.DataFrame) -> tuple[pd.DatetimeIndex, NDArray[Any], NDArray[Any]]:
    """Entry times, running net R and drawdown of trades taken in one joint system.

    Args:
        trades: Trades in entry-time order with columns ``wall`` and ``near_net``.

    Returns:
        Entry times, running sum of net R, and the running sum minus its running peak (at most zero).
    """
    walls = pd.DatetimeIndex(trades.wall)
    equity = trades.near_net.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    return walls, equity, equity - peak


def _draw_drawdown(bottom: Axes, walls: pd.DatetimeIndex, drawdown: NDArray[Any]) -> None:
    """Fill the drawdown below zero in red, with a thin outline.

    Args:
        bottom: Axes of the drawdown panel.
        walls: Entry times.
        drawdown: Drawdown in R, at most zero.
    """
    bottom.fill_between(walls, drawdown, 0.0, color="#c0504d", alpha=0.55, lw=0)
    bottom.plot(walls, drawdown, color="#8b2c28", lw=0.6)


def _draw_joint_portfolio(top: Axes, bottom: Axes, trades: pd.DataFrame) -> None:
    """Draw the joint portfolio of one period: each idea's running total, the whole, and its drawdown.

    Args:
        top: Axes for the running totals of cumulative net R.
        bottom: Axes for the drawdown of the whole portfolio.
        trades: Joint portfolio trades with columns ``scope``, ``wall`` and ``near_net``.
    """
    for k, idea in enumerate(IDEA_ORDER):
        t = trades[trades.scope == idea].sort_values("wall", kind="stable")
        if not len(t):
            continue
        walls, equity, _ = _total_curve(t)
        top.plot(
            walls,
            equity,
            color=IDEA_COLOURS[k],
            lw=0.9,
            label=f"{IDEA_LABEL[idea]}: {equity[-1]:+.1f} R",
        )
    whole = trades[trades.scope == "all"].sort_values("wall", kind="stable")
    walls, equity, drawdown = _total_curve(whole)
    top.plot(walls, equity, color="black", lw=1.8, label=f"All ideas together: {equity[-1]:+.1f} R")
    _draw_drawdown(bottom, walls, drawdown)
    for ax in (top, bottom):
        ax.axhline(0.0, color="#555555", lw=0.7)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)


def plot_mtf_equity_periods(
    panels: Sequence[tuple[pd.DataFrame, str]], out: Path, *, note: str | None = None
) -> Path:
    """Joint multi-timeframe equity of several periods side by side, one column per period.

    Each column shows the joint portfolio of one period: above, the running total in R after cost of each
    idea across its timeframes and of the whole portfolio, which runs every idea and timeframe together;
    below, the drawdown of the whole portfolio. Panels in a row share one R scale, so the periods compare
    directly.

    Args:
        panels: Pairs of joint portfolio trades (columns ``scope``, ``wall``, ``near_net``) and a column title.
        out: Destination PDF.
        note: Optional footnote, for example that a period is descriptive only.

    Returns:
        The destination path.
    """
    fig, axes = plt.subplots(
        2,
        len(panels),
        figsize=(5.4, 6.2),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [2.3, 1.0]},
    )
    for col, (trades, title) in enumerate(panels):
        top, bottom = axes[0, col], axes[1, col]
        _draw_joint_portfolio(top, bottom, trades)
        total = [
            label
            for label in top.get_legend_handles_labels()[1]
            if label.startswith("All ideas together")
        ]
        top.set_title(f"{title}\n{total[0]}" if total else title, fontsize=8.2, loc="left")
        bottom.set_xlabel("Entry time")
        bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0, 0].set_ylabel("Cumulative net R")
    axes[1, 0].set_ylabel("Drawdown (R)")
    handles: list[Any] = []
    names: list[str] = []
    for top in axes[0]:
        for handle, label in zip(*top.get_legend_handles_labels(), strict=True):
            name = label.rsplit(":", 1)[0]
            if name not in names:
                handles.append(handle)
                names.append(name)
    _footnote(fig, note, y=0.995, va="top")
    fig.tight_layout(rect=(0, 0.14, 1, 0.95 if note else 1))
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=6.8, frameon=False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_idea_panels(
    trades: pd.DataFrame, out: Path, *, period_label: str, note: str | None = None
) -> Path:
    """One subplot per trade idea, each showing its timeframes as separate lines on one shared scale.

    The ideas fill a two-column grid, one row per pair of ideas. Inside an idea's joint system one trade is open at
    a time across all of its timeframes. Each coloured line is the running total of one timeframe's trades within
    that system, and the black line is the idea's total. Panels in one row share an R scale fitted to that row's
    data; all panels share the entry-time axis. A single legend row sits under the grid.

    Args:
        trades: Joint portfolio trades with columns ``scope``, ``source_timeframe``, ``wall`` (entry time) and
            ``near_net`` (net R after cost).
        out: Destination PDF.
        period_label: Name of the period, used in the title and the entry-time label.
        note: Optional explanation printed under the title, for example that the period is descriptive only.

    Returns:
        The destination path.

    Raises:
        ValueError: If an idea has no joint trades, or a trade lies on a timeframe outside ``TF_ORDER``.
    """
    colour_of = dict(zip(TF_ORDER, TIMEFRAME_COLOURS, strict=True))
    nrows = (len(IDEA_ORDER) + 1) // 2
    fig, axes = plt.subplots(
        nrows, 2, figsize=(5.4, 2.6 * nrows + 0.9), sharex=True, sharey="row", squeeze=False
    )
    ranges: list[tuple[float, float]] = []
    for ax, idea in zip(axes.ravel()[: len(IDEA_ORDER)], IDEA_ORDER, strict=True):
        t = trades[trades.scope == idea].sort_values("wall", kind="stable")
        if not len(t):
            raise ValueError(f"no joint trades for idea {idea!r}")
        unknown = sorted(set(t.source_timeframe) - set(TF_ORDER))
        if unknown:
            raise ValueError(f"timeframes outside the grid for idea {idea!r}: {unknown}")
        curves: list[NDArray[Any]] = []
        for tf in TF_ORDER:
            s_tf = t[t.source_timeframe == tf]
            if len(s_tf):
                walls, equity, _ = _total_curve(s_tf)
                ax.plot(walls, equity, color=colour_of[tf], lw=1.2)
                curves.append(equity)
        walls, total, _ = _total_curve(t)
        ax.plot(walls, total, color="black", lw=1.8)
        curves.append(total)
        ranges.append((min(float(c.min()) for c in curves), max(float(c.max()) for c in curves)))
        ax.axhline(0.0, color="#555555", lw=0.6)
        ax.set_title(f"{IDEA_LABEL[idea]}: {total[-1]:+.1f} R", fontsize=8.6, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.2)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for row in range(nrows):
        members = [ranges[i] for i in range(len(IDEA_ORDER)) if i // 2 == row]
        lo = min(0.0, min(m[0] for m in members))
        hi = max(0.0, max(m[1] for m in members))
        pad = 0.06 * (hi - lo)
        bottom_lim = float(np.floor((lo - pad) / 10.0) * 10.0)
        top_lim = float(np.ceil((hi + pad) / 10.0) * 10.0)
        axes[row, 0].set_ylim(bottom_lim, top_lim)
        axes[row, 1].set_ylim(bottom_lim, top_lim)
    for ax in axes.ravel()[len(IDEA_ORDER) :]:
        ax.axis("off")
    handles = [Line2D([0], [0], color=colour_of[tf], lw=1.6, label=tf) for tf in TF_ORDER]
    handles.append(Line2D([0], [0], color="black", lw=1.8, label="Idea total"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.6, frameon=False)
    fig.suptitle(f"Trade ideas by timeframe, {period_label}", fontsize=9.6, x=0.02, ha="left")
    fig.text(0.5, 0.075, f"Entry time, {period_label}", ha="center", fontsize=8.4)
    fig.supylabel("Cumulative net R", fontsize=8.4)
    if note:
        fig.text(0.02, 0.955, textwrap.fill(note, 110), fontsize=6.8, color="#555555", va="top")
    fig.tight_layout(rect=(0.02, 0.13, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)
    return out


STOP_TF_ORDER = ["M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"]


def plot_stop_range_by_timeframe(
    ranges: pd.DataFrame, out: Path, *, period_label: str, note: str | None = None
) -> Path:
    """Session range in ATR units of each setup timeframe, against the 1 to 3 ATR stop band.

    For each timeframe: the middle half of the range so far in the cash session and of the full session, both in
    ATR of the setup timeframe, with the median marked. A diamond marks the median swing stop the product placed.
    Vertical lines mark 1, 2 and 3 ATR. The scale is logarithmic because the timeframes span several decades.

    Args:
        ranges: Range table with columns ``timeframe``, ``session_so_far_atr_p25``, ``session_so_far_atr_median``,
            ``session_so_far_atr_p75``, ``session_full_atr_p25``, ``session_full_atr_median``,
            ``session_full_atr_p75`` and ``product_stop_atr_median``.
        out: Destination PDF.
        period_label: Name of the period, used in the title.
        note: Optional explanation printed under the figure.

    Returns:
        The destination path.
    """
    rows = ranges.set_index("timeframe").reindex(
        [tf for tf in STOP_TF_ORDER if tf in set(ranges.timeframe)]
    )
    rows = rows.iloc[::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for atr in (1.0, 2.0, 3.0):
        ax.axvline(atr, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.text(
            atr,
            len(rows) - 0.45,
            f"{atr:g} ATR",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#555555",
        )
    for offset, prefix, colour, label in (
        (0.17, "session_full_atr", "#7f7f7f", "Full session"),
        (-0.17, "session_so_far_atr", "#56B4E9", "Session so far"),
    ):
        lo, mid, hi = (rows[f"{prefix}_{q}"].to_numpy(float) for q in ("p25", "median", "p75"))
        ax.hlines(y + offset, lo, hi, color=colour, lw=5, alpha=0.8, label=label)
        ax.plot(mid, y + offset, "o", color="black", ms=3)
    ax.plot(
        rows["product_stop_atr_median"].to_numpy(float),
        y,
        "D",
        color="#D55E00",
        ms=5,
        label="Median swing stop",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.4, 60)
    ax.set_xticks([0.5, 1, 2, 3, 5, 10, 20, 50])
    ax.set_xticklabels(["0.5", "1", "2", "3", "5", "10", "20", "50"])
    ax.set_yticks(y)
    ax.set_yticklabels(rows.index.tolist())
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.set_xlabel("Range or stop, in ATR of the setup timeframe (log scale)", fontsize=8)
    ax.set_ylabel("Setup timeframe", fontsize=8)
    ax.tick_params(labelsize=7.2)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle(
        f"Session range against the stop band, {period_label}", fontsize=9.2, x=0.02, ha="left"
    )
    if note:
        fig.text(0.02, 0.01, textwrap.fill(note, 100), fontsize=6.8, color="#555555", va="bottom")
    fig.tight_layout(rect=(0, 0.06 if note else 0.0, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fixed_stop_by_timeframe(
    by_timeframe: pd.DataFrame,
    out: Path,
    *,
    period_label: str,
    reward_risk: float = 2.0,
    note: str | None = None,
) -> Path:
    """Gross and net R of fixed stops of 1 to 3 ATR, one panel per setup timeframe, against random entries.

    Each panel is one timeframe, pooled over the five ideas, with a fixed exit at ``reward_risk`` times the stop.
    Dashed: gross R before costs. Solid: net R after tick costs. Dotted grey: random entries of the same geometry,
    before costs. All panels share one R scale.

    Args:
        by_timeframe: Table with columns ``timeframe``, ``k_atr``, ``rr``, ``trades``, ``gross_mean_r``,
            ``net_mean_r`` and ``random_gross_mean_r``.
        out: Destination PDF.
        period_label: Name of the period, used in the title.
        reward_risk: Fixed exit as a multiple of the stop, shown in the figure.
        note: Optional explanation printed under the figure.

    Returns:
        The destination path.
    """
    table = by_timeframe[np.isclose(by_timeframe.rr, reward_risk)]
    present = [tf for tf in STOP_TF_ORDER if tf in set(table.timeframe)]
    fig, axes = plt.subplots(3, 3, figsize=(5.4, 5.6), sharex=True, sharey=True)
    for ax, tf in zip(axes.ravel(), present, strict=False):
        t = table[table.timeframe == tf].sort_values("k_atr")
        ax.axhline(0.0, color="#555555", lw=0.6)
        ax.plot(t.k_atr, t.gross_mean_r, "--", color="#E69F00", lw=1.2, label="Gross, before costs")
        ax.plot(t.k_atr, t.net_mean_r, "-", color="#0072B2", lw=1.6, label="Net, after costs")
        ax.plot(
            t.k_atr,
            t.random_gross_mean_r,
            ":",
            color="#777777",
            lw=1.2,
            label="Random entries, before costs",
        )
        ax.set_title(f"{tf}, {int(t.trades.iloc[0]):,} trades", fontsize=7.8, loc="left")
        ax.set_xticks([1, 1.5, 2, 2.5, 3])
        ax.set_xticklabels(["1", "1.5", "2", "2.5", "3"])
        ax.tick_params(labelsize=6.6)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(present) :]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    fig.suptitle(
        f"Fixed {reward_risk:g}R exit with a fixed stop of 1 to 3 ATR, {period_label}",
        fontsize=9.2,
        x=0.02,
        ha="left",
    )
    fig.supxlabel("Stop distance, ATR of the setup timeframe", fontsize=8, y=0.1)
    fig.supylabel("Mean R per candidate", fontsize=8)
    if note:
        fig.text(0.02, 0.003, textwrap.fill(note, 100), fontsize=6.8, color="#555555", va="bottom")
    fig.tight_layout(rect=(0.02, 0.13 if note else 0.11, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)
    return out


__all__ = [
    "plot_exit_mix",
    "plot_fixed_stop_by_timeframe",
    "plot_gate_heatmap",
    "plot_idea_rr_by_timeframe",
    "plot_idea_panels",
    "plot_mtf_equity_periods",
    "plot_stop_range_by_timeframe",
    "plot_timeframe_outcomes",
]
