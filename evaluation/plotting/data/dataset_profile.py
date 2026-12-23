"""Dataset characterisation figures: return shape, spreads, feature histograms, split timeline.

Every function takes the already-selected series or frame; callers choose the split and
period, so the same figures can describe any dataset without reading study paths.
"""

from __future__ import annotations

import collections
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    LABEL_SIZE,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
)
from evaluation.plotting.shared.labels import display_label, header_label


@dataclass(frozen=True)
class SplitSpan:
    """A labelled period on a split timeline."""

    label: str
    start: str
    end: str
    colour: str


@dataclass(frozen=True)
class Marker:
    """A dated vertical line on a split timeline."""

    stamp: str
    label: str


def log_returns_pct(close: pd.Series) -> pd.Series:
    """Consecutive log returns of ``close`` in percent, without NaNs.

    Args:
        close: Close prices in bar order.

    Returns:
        Percent log returns, one per bar after the first, named log_return_pct.
    """
    log_close = pd.Series(np.log(close.to_numpy(dtype=float)), index=close.index)
    return (log_close.diff().dropna() * 100.0).rename("log_return_pct")


@figure_style
def plot_return_shape(
    returns_pct: pd.Series,
    *,
    title: str,
    display_quantiles: tuple[float, float] = (0.005, 0.995),
    bins: int = 120,
) -> Figure:
    """Histogram of returns over a central display range, with a normal fit.

    The display range only changes what is shown; the count of returns outside it is
    stated in the title so no observation disappears silently.

    Args:
        returns_pct: Log returns in percent.
        title: Panel title.
        display_quantiles: Lower and upper quantiles that set the displayed range.
        bins: Number of histogram bins.

    Returns:
        The figure.
    """
    values = returns_pct.to_numpy(dtype=float)
    lo, hi = np.quantile(values, display_quantiles)
    shown = values[(values >= lo) & (values <= hi)]
    outside = int(values.size - shown.size)
    mean, sd = float(values.mean()), float(values.std())
    xs = np.linspace(lo, hi, 400)
    density = np.exp(-0.5 * ((xs - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.0, 4.0))
        ax.hist(shown, bins=bins, density=True, color=OKABE_ITO[0], alpha=0.85, label="Returns")
        ax.plot(xs, density, color=OKABE_ITO[3], label="Normal fit")
        ax.set_xlabel("Log return (%)")
        ax.set_ylabel("Density")
        note = f"{outside:,} returns outside the display range"
        ax.set_title(f"{title} ({note})" if title else note)
        ax.legend(fontsize=NOTE_SIZE)
    return fig


@figure_style
def plot_spread_histogram(spread: pd.Series, *, title: str, bins: int = 120) -> Figure:
    """Log-count histogram of a spread series with its median marked.

    Args:
        spread: Bid-ask spread values; non-finite values are dropped.
        title: Panel title.
        bins: Number of histogram bins.

    Returns:
        The figure.
    """
    values = spread.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    median = float(np.median(values))
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.0, 4.0))
        ax.hist(values, bins=bins, color=OKABE_ITO[0])
        ax.set_yscale("log")
        ax.axvline(median, color=OKABE_ITO[3], linestyle="--", label=f"median {median:.4g}")
        ax.set_xlabel("spread (price units)")
        ax.set_ylabel("count (log)")
        ax.set_title(title)
        ax.legend(fontsize=NOTE_SIZE)
    return fig


@figure_style
def plot_feature_grid(
    frame: pd.DataFrame,
    *,
    title: str,
    ncols: int = 4,
    display_quantiles: tuple[float, float] = (0.005, 0.995),
) -> Figure:
    """Histogram per column, each clipped to its central display range.

    Args:
        frame: Feature table with one histogram per column.
        title: Figure title.
        ncols: Panels per row.
        display_quantiles: Lower and upper quantiles that set each panel's range.

    Returns:
        The figure.
    """
    columns = list(frame.columns)
    nrows = max(1, int(np.ceil(len(columns) / ncols)))
    with plt.rc_context(FIGURE_RC):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figure_size(3.0 * ncols, 2.5 * nrows), squeeze=False
        )
        flat = axes.ravel()
        for ax in flat[len(columns) :]:
            ax.set_axis_off()
        for ax, column in zip(flat, columns, strict=False):
            values = frame[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            lo, hi = np.quantile(values, display_quantiles) if values.size else (0.0, 1.0)
            if hi <= lo:
                hi = lo + 1e-12
            ax.hist(values[(values >= lo) & (values <= hi)], bins=60, color=OKABE_ITO[0])
            ax.set_title(textwrap.fill(display_label(str(column)), 36), fontsize=NOTE_SIZE)
            ax.tick_params(labelsize=7)
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig


@figure_style
def plot_quality_table(table: pd.DataFrame, *, title: str) -> Figure:
    """Render a metrics-by-group table (metrics as rows, groups as columns).

    Args:
        table: Metrics-by-group table, metrics as rows and groups as columns.
        title: Figure title.

    Returns:
        The figure.
    """
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(9.0, 0.45 * (len(table) + 2)))
        ax.axis("off")
        cells = table.astype(str).to_numpy()
        grid = ax.table(
            cellText=cells.tolist(),
            rowLabels=[header_label(str(index)) for index in table.index],
            colLabels=[header_label(str(column)) for column in table.columns],
            loc="center",
            cellLoc="left",
        )
        grid.auto_set_font_size(False)
        grid.set_fontsize(8.5)
        grid.scale(1.0, 1.35)
        ax.set_title(title)
    return fig


@figure_style
def plot_split_timeline(
    spans: Sequence[SplitSpan],
    *,
    origin: str,
    end: str,
    markers: Sequence[Marker] = (),
    title: str,
) -> Figure:
    """Horizontal timeline of labelled periods with optional dated markers.

    Args:
        spans: Periods with start, end and colour, each drawn as one bar.
        origin: Date at the left edge of the timeline.
        end: Last date of the timeline.
        markers: Dated markers drawn along the timeline; none by default.
        title: Figure title.

    Returns:
        The figure.
    """
    base = pd.Timestamp(origin)
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(11.0, 3.0))
        for span in spans:
            left = (pd.Timestamp(span.start) - base).days
            width = (pd.Timestamp(span.end) - pd.Timestamp(span.start)).days
            ax.broken_barh([(left, width)], (0.35, 0.4), facecolors=span.colour, alpha=0.85)
            ax.text(left + width / 2, 0.82, span.label, ha="center", fontsize=NOTE_SIZE)
        for index, marker in enumerate(markers):
            x = (pd.Timestamp(marker.stamp) - base).days
            ax.axvline(x, color=OKABE_ITO[3], linestyle="--", lw=0.9)
            ax.text(
                x - 3,
                0.12 - 0.08 * index,
                marker.label,
                fontsize=NOTE_SIZE,
                color=OKABE_ITO[3],
                ha="right",
            )
        ticks = pd.date_range(base.normalize(), end, freq="QS")
        ax.set_xticks([(t - base).days for t in ticks], [t.strftime("%Y-%m") for t in ticks])
        ax.set_xlim(0, (pd.Timestamp(end) - base).days + 5)
        ax.set_ylim(-0.05, 1.0)
        ax.set_yticks([])
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.set_title(title)
    return fig


TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")


def bars_per_day(bars: pd.DataFrame) -> pd.Series:
    """Bar count for each calendar day of the index.

    Args:
        bars: Bar table with a DatetimeIndex.

    Returns:
        Bar count for each calendar day.
    """
    return bars.groupby(pd.DatetimeIndex(bars.index).normalize()).size()


def gap_share_by_month(bars: pd.DataFrame, *, flag_col: str = "gap_flag") -> pd.Series:
    """Share of bars flagged in ``flag_col`` for each calendar month.

    Args:
        bars: Bar table with a DatetimeIndex.
        flag_col: Column marking gap bars, read as a number.

    Returns:
        Share of flagged bars for each calendar month.
    """
    return bars[flag_col].astype(float).groupby(pd.DatetimeIndex(bars.index).to_period("M")).mean()


@figure_style
def plot_bars_per_day_and_gaps(
    bars: pd.DataFrame, *, title: str, flag_col: str = "gap_flag"
) -> Figure:
    """Histogram of bars per day, beside the monthly share of gap-flagged bars.

    Args:
        bars: Bar table with a DatetimeIndex.
        title: Figure title.
        flag_col: Column marking gap bars.

    Returns:
        The figure.
    """
    per_day = bars_per_day(bars)
    gaps = gap_share_by_month(bars, flag_col=flag_col)
    with plt.rc_context(FIGURE_RC):
        fig, (ax_day, ax_gap) = plt.subplots(1, 2, figsize=figure_size(11, 4.2))
        ax_day.hist(per_day.to_numpy(), bins=40, color=OKABE_ITO[0])
        ax_day.set_xlabel("bars per calendar day")
        ax_day.set_ylabel("Days")
        ax_day.set_title(f"Bars per day ({len(per_day)} days)")
        ax_gap.bar(gaps.index.astype(str), gaps.to_numpy(), color=OKABE_ITO[3])
        ax_gap.set_ylabel("share of bars flagged as gaps")
        ax_gap.set_title("Gap-flag share by month")
        ax_gap.tick_params(axis="x", rotation=60)
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig


def bar_quality_summary(bars: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Quality counts for each named bar file: metrics as rows, files as columns.

    Args:
        bars: Mapping from file name to bar table.

    Returns:
        Quality counts with metrics as rows and files as columns.
    """
    summary = {
        name: {
            "rows": len(frame),
            "first bar": str(frame.index.min()),
            "last bar": str(frame.index.max()),
            "missing close": int(frame["close"].isna().sum()),
            "gap-flagged": int(frame["gap_flag"].sum()),
            "duplicate stamps": int(frame.index.duplicated().sum()),
        }
        for name, frame in bars.items()
    }
    return pd.DataFrame(summary)


@figure_style
def plot_feature_families(
    columns: Sequence[str],
    *,
    title: str,
    timeframes: Sequence[str] = TIMEFRAMES,
    top_n: int = 25,
) -> Figure:
    """Largest feature-name families beside the column count for each timeframe prefix.

    Columns with no timeframe prefix are counted under ``none``.

    Args:
        columns: Feature column names.
        title: Figure title.
        timeframes: Timeframe prefixes to group by, such as m1 or m5.
        top_n: Number of largest name families to show.

    Returns:
        The figure.
    """
    families = collections.Counter(name.split("_")[0] for name in columns)
    prefixes = collections.Counter(
        next((tf for tf in timeframes if name.startswith(f"{tf}_")), "none") for name in columns
    )
    top = families.most_common(top_n)
    order = [tf for tf in timeframes if tf in prefixes] + ["none"]
    with plt.rc_context(FIGURE_RC):
        fig, (ax_f, ax_t) = plt.subplots(
            1, 2, figsize=figure_size(11.5, 5.4), gridspec_kw={"width_ratios": [1.6, 1]}
        )
        ax_f.barh(
            [display_label(n) for n, _ in top][::-1], [c for _, c in top][::-1], color=OKABE_ITO[0]
        )
        ax_f.set_xlabel("Columns")
        ax_f.set_title(f"Top {top_n} feature families ({len(columns)} columns)")
        ax_t.bar(order, [prefixes.get(tf, 0) for tf in order], color=OKABE_ITO[2])
        ax_t.set_ylabel("Columns")
        ax_t.set_title("Columns by timeframe prefix")
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig
