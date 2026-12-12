"""PDF of the trade-idea report: every idea on every timeframe alone, signal overlap, pause rules and sample orders.

Outcomes come from ``outcomes.trade_rule_outcomes`` with costs from ``costs.tick_costs``. Sample orders are drawn
by the framework's per-trade plot module. Descriptive only: the report states its evidence note on the first page.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from matplotlib.table import Table  # noqa: E402
from numpy.typing import NDArray

from evaluation.plotting.orders.charts import plot_per_trade_orders  # noqa: E402
from evaluation.trade_ideas.descriptions import (  # noqa: E402
    DESCRIPTIONS,
    DISPLAY_NAMES,
    SKETCHES,
    Sketch,
)
from evaluation.trade_ideas.settings import TradeIdeaSettings, wall_clock  # noqa: E402
from evaluation.trade_ideas.statistics import (
    Overlap,
    PauseRule,
    after_loss_table,
    pause_table,
)  # noqa: E402
from features.context.entry_ideas import zone_contexts  # noqa: E402

PAGE = (11.7, 8.3)


def _rows(frame: pd.DataFrame) -> list[SimpleNamespace]:
    """Rows of a frame as attribute records, so the page code reads them by name.

    Args:
        frame: Table to convert.

    Returns:
        One attribute record per row.
    """
    return [
        SimpleNamespace(**{str(k): v for k, v in record.items()})
        for record in frame.to_dict("records")
    ]


ZONE_FILL = "#2a78d6"
YEAR_COLOURS = ("#2a78d6", "#eb6834", "#7f7f7f", "#2e7d32")
ZONE_COLUMNS = re.compile(
    r"(^|_)(ob|fvg|ifvg)_(bull|bear)_(active|low|high)$|^po3_|(^|_)sweep_(high|low)(_wick)?$|last_swing_(high|low)$"
)
STOP_TEXT = {
    "swing": [
        "  Stop: the nearest swing (any timeframe, M1 included) beyond the setup's zone: below a demand zone, above a supply zone."
    ],
    "zone_edge": [
        "  Stop: the nearest FVG/IFVG zone edge beyond entry: below a demand zone, above a supply zone. Order blocks keep the swing stop."
    ],
    "gap_candle": [
        "  Stop: below the low (above the high) of the candle that created the matching FVG/IFVG gap. "
        "Order blocks keep the swing stop."
    ],
}
STOP_TITLE = {
    "swing": "",
    "zone_edge": " (stop: FVG/IFVG zone edge)",
    "gap_candle": " (stop: gap-creating candle)",
}
TF_HEAD = [
    "TF",
    "signals",
    "ignored:\nin trade",
    "ignored:\npause/cap",
    "trades",
    "win",
    "target",
    "stop",
    "day\nclose",
    "median\nRR",
    "R before\ncost",
    "random\nentry",
    "edge 95%\nrange",
    "R after\ncost",
    "total R",
    "worst\nfall",
]


@dataclass(frozen=True)
class ReportInputs:
    """Everything the report draws, prepared by the statistics and cost stages."""

    settings: TradeIdeaSettings
    live: pd.DataFrame
    results: pd.DataFrame
    taken_by: dict[tuple[str, str], pd.DataFrame]
    overlap: Overlap
    pause_rules: list[PauseRule]
    bars: pd.DataFrame
    features_path: Path
    max_slip: float
    breakeven_buffer: float
    min_rr: float = 1.0


def _text_page(pdf: PdfPages, title: str, lines: list[str], size: float = 10.5) -> None:
    """Write a page of plain text lines.

    Args:
        pdf: Open PDF pages file.
        title: Page heading.
        lines: Text lines, in order.
        size: Font size.
    """
    fig = plt.figure(figsize=PAGE)
    fig.text(0.05, 0.93, title, fontsize=16, weight="bold")
    fig.text(0.05, 0.87, "\n".join(lines), fontsize=size, va="top", linespacing=1.55)
    pdf.savefig(fig)
    plt.close(fig)


def _table(
    ax: Axes,
    rows: Sequence[Sequence[Any]],
    header: list[str],
    size: float = 7,
    widths: list[float] | None = None,
) -> Table:
    """Draw a formatted table on the axes.

    Args:
        ax: Axes to draw on.
        rows: Table body rows.
        header: Column headers.
        size: Font size.
        widths: Relative column widths.

    Returns:
        The table artist.
    """
    ax.axis("off")
    painted = ax.table(
        cellText=rows, colLabels=header, loc="upper center", cellLoc="right", colWidths=widths
    )
    painted.auto_set_font_size(False)
    painted.set_fontsize(size)
    painted.scale(1, 1.25)
    for (row, _), cell in painted.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#eef2f7")
            cell.set_text_props(weight="bold")
    return painted


def _pct(value: float) -> str:
    """Format a fraction as a whole percentage, or a dash when it is not finite.

    Args:
        value: Fraction to format.

    Returns:
        The formatted string.
    """
    return "-" if not np.isfinite(value) else f"{value:.0%}"


def _num(value: float, digits: int = 2) -> str:
    """Format a number with a sign, or a dash when it is not finite.

    Args:
        value: Number to format.
        digits: Decimal places.

    Returns:
        The formatted string.
    """
    return "-" if not np.isfinite(value) else f"{value:+.{digits}f}"


class TradeIdeaPages:
    """Page writer: holds the prepared inputs and draws each page from them."""

    def __init__(self, inputs: ReportInputs, work_dir: Path) -> None:
        """Hold the report inputs and derived bar times for drawing.

        Args:
            inputs: Report inputs.
            work_dir: Directory that receives the chart images.
        """
        self.inputs = inputs
        self.settings = inputs.settings
        self.results = inputs.results
        self.taken_by = inputs.taken_by
        self.work_dir = work_dir
        self.bars = inputs.bars
        self.bt = (
            pd.DatetimeIndex(inputs.bars.index)
            .tz_convert("UTC")
            .to_numpy(dtype="datetime64[ns]")
            .view("i8")
        )
        self.op = inputs.bars["open"].to_numpy(float)
        self.cl = inputs.bars["close"].to_numpy(float)
        wall_bars = pd.DatetimeIndex(
            wall_clock(pd.DatetimeIndex(inputs.bars.index), self.settings.wall_clock_tz)
        )
        self.buy_hold = (
            pd.Series(self.cl - self.cl[0], index=wall_bars).resample("1h").last().dropna()
        )
        self.feats = self._zone_features()
        self._feature_stamps = (
            pd.DatetimeIndex(self.feats.index)
            .tz_convert("UTC")
            .to_numpy(dtype="datetime64[ns]")
            .view("i8")
        )

    def _zone_features(self) -> pd.DataFrame:
        """Load the zone feature columns, indexed on the bars' timezone.

        Returns:
            Zone feature columns indexed by bar time.
        """
        names = pq.ParquetFile(self.inputs.features_path).schema.names
        columns = ["datetime", *(n for n in names if ZONE_COLUMNS.search(n))]
        feats: pd.DataFrame = pq.read_table(self.inputs.features_path, columns=columns).to_pandas()
        feats = feats.set_index("datetime") if "datetime" in feats.columns else feats
        feats.index = pd.DatetimeIndex(feats.index).tz_convert(
            pd.DatetimeIndex(self.inputs.bars.index).tz
        )
        return feats

    def _name(self, setup_id: str) -> str:
        """Display name of an idea.

        Args:
            setup_id: Idea identifier.

        Returns:
            Display name, or the identifier when none is set.
        """
        return DISPLAY_NAMES.get(setup_id, setup_id)

    def _idea_timeframes(self, setup_id: str) -> list[str]:
        """Timeframes on which an idea has taken trades.

        Args:
            setup_id: Idea identifier.

        Returns:
            Timeframes with at least one taken trade, in configured order.
        """
        return [
            tf
            for tf in self.settings.timeframes
            if (setup_id, tf) in self.taken_by and len(self.taken_by[setup_id, tf])
        ]

    def _tf_rows(self, setup_id: str, year: int) -> list[list[Any]]:
        """Table rows for one idea across its timeframes in one year.

        Args:
            setup_id: Idea identifier.
            year: Report year.

        Returns:
            Formatted rows, one per timeframe.
        """
        rows: list[list[Any]] = []
        for r in _rows(self.results[(self.results.idea == setup_id) & (self.results.year == year)]):
            span = "-" if not np.isfinite(r.low) else f"{r.low:+.2f} to {r.high:+.2f}"
            rows.append(
                [
                    r.tf,
                    r.signals,
                    r.in_trade,
                    r.pause + r.day_cap,
                    r.trades,
                    _pct(r.win),
                    _pct(r.target),
                    _pct(r.stop),
                    _pct(r.close),
                    "-" if not np.isfinite(r.rr) else f"{r.rr:.1f}",
                    _num(r.gross),
                    _num(r.rnd),
                    span,
                    _num(r.net),
                    _num(r.total, 1),
                    "-" if not r.trades else f"{r.fall:.1f}",
                ]
            )
        return rows

    # --- front matter -----------------------------------------------------------------------------
    def front_text(
        self,
        pdf: PdfPages,
        title: str,
        combos: int,
        positive: dict[int, pd.DataFrame],
        both: list[tuple[str, str]],
        beats: int,
        tested: int,
        total_signals: int,
        in_trade: int,
    ) -> None:
        """Write the summary page: signal window, trade counts, and combinations positive after cost.

        Args:
            pdf: Open PDF pages file.
            title: Page title.
            combos: Number of idea and timeframe combinations tested.
            positive: Positive-after-cost combinations, keyed by report year.
            both: Combinations positive in every report year.
            beats: Combination-years beating random entries.
            tested: Combination-years with at least 30 trades.
            total_signals: All signals.
            in_trade: Signals that fired while the idea's trade was open.
        """
        s = self.settings
        start, end = s.signal_window
        lo_h, lo_m = divmod(start, 60)
        hi_h, hi_m = divmod(end, 60)
        slip = self.inputs.max_slip
        years = s.report_years
        farther = " A farther swing is never used." if s.stop_rule == "swing" else ""
        _text_page(
            pdf,
            title + STOP_TITLE[s.stop_rule],
            [
                "The trade rule used everywhere in this document",
                "  Zone: an order block is dead once a candle body goes beyond its far edge, and a retest must close back outside it.",
                f"  Entry: open of the next 1-minute bar after the signal. Signals in {lo_h:02d}:{lo_m:02d} to {hi_h:02d}:{hi_m:02d} "
                f"({s.session_tz} session time), after the first {s.signal_skip_minutes} minutes.",
                *STOP_TEXT[s.stop_rule],
                f"  If that stop is closer than {s.min_stop_atr:g} ATR (14 candles) of the setup's own timeframe there is no trade.{farther}",
                f"  A stop wider than {s.max_stop_atr:g} ATR of that timeframe is not traded.",
                f"  Target: the nearest real level at least {self.inputs.min_rr:g} stop away.",
                f"  Breakeven: once the trade is 1R in profit, the stop moves to entry plus {self.inputs.breakeven_buffer:g} points (the product's rule).",
                f"  Exit: the stop, the target, or the {s.day_close} {s.wall_clock_tz} day close. A signal during a trade is ignored.",
                f"  Limits: one trade at a time, {s.pause_minutes_after_trade} minutes pause after a trade, at most {s.max_trades_per_day} trades a day.",
                "  Cost: from the tick quotes, not a fixed number. Entry pays the spread and any adverse move from the open;",
                f"  stop, breakeven and day-end exits pay adverse slippage (each capped at {slip:g} points) plus the spread on a short.",
                "  Targets are limit fills with no slippage. Trades with missing quotes are left out.",
                f"  An entry whose spread plus adverse move exceeds {slip:g} points is refused, not opened.",
                "",
                "What the numbers say",
                f"  {combos} idea and timeframe combinations were tested. {in_trade:,} of {total_signals:,} signals fired while that idea's trade was open.",
                "  Profitable after cost with 30 or more trades: "
                + ", ".join(f"{len(positive[y])} in {y}" for y in years)
                + f", {len(both)} in all of them.",
                "  "
                + (
                    "In every year: " + ", ".join(f"{self._name(a)} {b}" for a, b in both)
                    if both
                    else "No combination is profitable after cost in every year."
                ),
                f"  Better than random entries with a 95% range above zero (30+ trades): {beats} of {tested} combination-years.",
                "  With this many tests, a few are expected to look good by chance.",
                "",
                "These are rule-based tests of the ideas, not the trained agent. "
                + s.evidence_note,
                "",
                "Contents: signal overlap; pause after a loss; all combinations at a glance; then for each idea:",
                "the sketch, the numbers per timeframe, the running total per timeframe, and sample orders.",
            ],
        )

    def overlap_page(self, pdf: PdfPages) -> None:
        """Write the overlap page: a heatmap of shared entries between ideas, with the shares in words.

        Args:
            pdf: Open PDF pages file.
        """
        o = self.inputs.overlap
        names = [self._name(k) for k in self.settings.ideas]
        fig, (heat, words) = plt.subplots(1, 2, figsize=PAGE, width_ratios=[1.1, 1])
        fig.suptitle("Do signals overlap? Same bar, same direction", fontsize=14, weight="bold")
        heat.imshow(o.matrix, cmap="Blues", vmin=0, vmax=1)
        heat.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
        heat.set_yticks(range(len(names)), names, fontsize=8)
        heat.set_title(
            "share of the row idea's moments where the column idea also signals", fontsize=8
        )
        for r in range(len(names)):
            for c in range(len(names)):
                heat.text(
                    c,
                    r,
                    f"{o.matrix[r, c]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if o.matrix[r, c] > 0.55 else "black",
                )
        words.axis("off")
        words.text(
            0,
            0.98,
            "\n".join(
                [
                    f"Signals that could be traded: {o.signals:,}",
                    f"Distinct moments (bar + direction): {o.moments:,}",
                    "",
                    f"Share a moment with another signal: {o.shared:.0%}",
                    f"  with a different idea: {o.other_idea:.0%}",
                    f"  with the same idea on another timeframe: {o.other_timeframe:.0%}",
                    f"Have a signal in the opposite direction: {o.opposite:.0%}",
                    f"Exactly the same order (stop and target): {o.identical:,}",
                    "",
                    "How the overlap is removed",
                    "  One trade at a time: when several signals",
                    "  fire together, only one order is placed and",
                    "  the others are ignored while it is open.",
                    "  So overlap cannot double the position.",
                    "  It still matters for counting: do not add",
                    "  the ideas' results together.",
                ]
            ),
            va="top",
            fontsize=10,
            linespacing=1.5,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        pdf.savefig(fig)
        plt.close(fig)

    def pause_page(
        self,
        pdf: PdfPages,
        pause_rows: Sequence[Sequence[Any]],
        after_rows: Sequence[Sequence[Any]],
    ) -> None:
        """Write the pause-rule page: outcomes with each pause rule, after any trade and after a loss.

        Args:
            pdf: Open PDF pages file.
            pause_rows: Rows of (rule, year, trades, win share, R per trade, total R, worst fall).
            after_rows: Rows of the after-loss table.
        """
        fig, (top, bottom) = plt.subplots(2, 1, figsize=PAGE, height_ratios=[1.25, 1])
        fig.suptitle(
            "Pause after a loss: the active ideas together, one trade at a time",
            fontsize=14,
            weight="bold",
        )
        rows = [
            [name, year, n, _pct(win), _num(per, 3), _num(total, 1), f"{fall:.1f}"]
            for name, year, n, win, per, total, fall in pause_rows
        ]
        _table(
            top,
            rows,
            [
                "pause rule",
                "year",
                "trades",
                "win",
                "R per trade after cost",
                "total R",
                "worst fall (R)",
            ],
            9,
            widths=[0.25, 0.09, 0.09, 0.09, 0.2, 0.11, 0.14],
        )
        bottom.set_title(
            "With no pause at all: how do trades taken soon after a loss do?", fontsize=11
        )
        after = [
            [label, year, n, _pct(win), _num(per, 3)] for label, year, n, win, per in after_rows
        ]
        _table(
            bottom,
            after,
            ["when the trade was opened", "year", "trades", "win", "R per trade after cost"],
            9,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        pdf.savefig(fig)
        plt.close(fig)

    def glance_page(self, pdf: PdfPages) -> None:
        """Write the glance page: R per trade after cost for every combination, by year, with trade counts.

        Args:
            pdf: Open PDF pages file.
        """
        s = self.settings
        ideas = list(s.ideas)
        fig, axes = plt.subplots(len(s.report_years), 1, figsize=PAGE, squeeze=False)
        fig.suptitle(
            "All combinations at a glance: R per trade after cost (number of trades below)",
            fontsize=14,
            weight="bold",
        )
        for ax, year in zip(axes.ravel(), s.report_years, strict=False):
            by = self.results[self.results.year == year]
            grid, counts = (
                np.full((len(ideas), len(s.timeframes)), np.nan),
                np.zeros((len(ideas), len(s.timeframes)), int),
            )
            for r in _rows(by):
                if r.idea in ideas and r.tf in s.timeframes:
                    a, b = ideas.index(r.idea), s.timeframes.index(r.tf)
                    grid[a, b], counts[a, b] = r.net, r.trades
            ax.imshow(np.ma.masked_invalid(grid), cmap="RdBu", vmin=-0.4, vmax=0.4, aspect="auto")
            ax.set_xticks(range(len(s.timeframes)), list(s.timeframes), fontsize=9)
            ax.set_yticks(range(len(ideas)), [self._name(k) for k in ideas], fontsize=9)
            ax.set_title(str(year), fontsize=11)
            for a in range(len(ideas)):
                for b in range(len(s.timeframes)):
                    if counts[a, b]:
                        faded = counts[a, b] < 30
                        ax.text(
                            b,
                            a,
                            f"{grid[a, b]:+.2f}\n{counts[a, b]}",
                            ha="center",
                            va="center",
                            fontsize=7.5,
                            color="#999999"
                            if faded
                            else ("white" if abs(grid[a, b]) > 0.25 else "black"),
                        )
        fig.text(
            0.05,
            0.02,
            "Blue: gained. Red: lost. Grey figures: fewer than 30 trades, too few to read.",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
        pdf.savefig(fig)
        plt.close(fig)

    # --- per idea ---------------------------------------------------------------------------------
    def idea_cover(self, pdf: PdfPages, setup_id: str) -> None:
        """Write one idea's cover page: its name, description and a sketch of the setup.

        Args:
            pdf: Open PDF pages file.
            setup_id: Idea identifier.
        """
        sketch: Sketch | None = SKETCHES.get(setup_id)
        fig, ax = plt.subplots(figsize=PAGE)
        fig.text(0.05, 0.93, self._name(setup_id), fontsize=18, weight="bold")
        fig.text(
            0.05, 0.89, textwrap.fill(DESCRIPTIONS.get(setup_id, ""), 120), fontsize=10.5, va="top"
        )
        if sketch is not None:
            fig.text(0.05, 0.09, textwrap.fill(sketch.caption, 120), fontsize=9.5, style="italic")
            count = len(sketch.candles)
            for low, high, label, first in sketch.zones:
                ax.add_patch(
                    Rectangle(
                        (first - 0.4, low),
                        count - first + 0.2,
                        high - low,
                        color=ZONE_FILL,
                        alpha=0.18,
                    )
                )
                ax.text(
                    count + 0.1, (low + high) / 2, label, color="#104281", va="center", fontsize=10
                )
            for value, label, colour in sketch.lines:
                ax.hlines(value, -0.4, count - 0.2, color=colour, ls="--")
                ax.text(count + 0.1, value, label, color=colour, va="center", fontsize=10)
            for i, (o_, h_, l_, c_) in enumerate(sketch.candles):
                colour = "#1a8a5a" if c_ >= o_ else "#c0392b"
                ax.vlines(i, l_, h_, color=colour, lw=1.2)
                ax.add_patch(
                    Rectangle((i - 0.25, min(o_, c_)), 0.5, max(abs(c_ - o_), 0.6), color=colour)
                )
            if sketch.entry:
                x, value = sketch.entry
                ax.add_patch(Circle((x, value), 0.01, color="#111111"))
                ax.plot([x], [value], marker="o", ms=11, mfc="none", mec="#111111", mew=2)
                ax.annotate(
                    "entry",
                    (x, value),
                    xytext=(8, 8),
                    textcoords="offset points",
                    fontsize=11,
                    weight="bold",
                )
            ax.set_xlim(-1, count + 4.5)
            ax.set_ylim(0, 100)
        ax.axis("off")
        fig.subplots_adjust(top=0.78, bottom=0.14, left=0.05, right=0.95)
        pdf.savefig(fig)
        plt.close(fig)

    def idea_numbers(self, pdf: PdfPages, setup_id: str) -> None:
        """Write one idea's numbers page: each timeframe tested alone with the nearest target, by year.

        Args:
            pdf: Open PDF pages file.
            setup_id: Idea identifier.
        """
        s = self.settings
        fig, axes = plt.subplots(len(s.report_years), 1, figsize=PAGE, squeeze=False)
        fig.suptitle(
            f"{self._name(setup_id)}: each timeframe tested alone (nearest target)",
            fontsize=13,
            weight="bold",
        )
        for ax, year in zip(axes.ravel(), s.report_years, strict=False):
            rows = self._tf_rows(setup_id, year)
            ax.set_title(str(year), fontsize=10, loc="left")
            if rows:
                painted = _table(
                    ax,
                    rows,
                    TF_HEAD,
                    6.5,
                    widths=[
                        0.035,
                        0.05,
                        0.055,
                        0.058,
                        0.045,
                        0.038,
                        0.042,
                        0.038,
                        0.042,
                        0.048,
                        0.055,
                        0.052,
                        0.1,
                        0.055,
                        0.052,
                        0.045,
                    ],
                )
                painted.scale(1.02, 1.0)
                for i, r in enumerate(
                    _rows(
                        self.results[(self.results.idea == setup_id) & (self.results.year == year)]
                    ),
                    start=1,
                ):
                    if np.isfinite(r.low) and (r.low > 0 or r.high < 0):
                        painted[i, 12].set_facecolor("#d8efdc" if r.low > 0 else "#f7d9d5")
            else:
                ax.axis("off")
        fig.text(
            0.04,
            0.02,
            "R is profit or loss in stop distances. Random entry: same year, time of day, side and stop and target sizes. "
            "A coloured range excludes zero.\n'Ignored' signals fired while this idea's trade was open, in the "
            f"{s.pause_minutes_after_trade} minutes after it, or after {s.max_trades_per_day} trades that day.",
            fontsize=7,
        )
        fig.subplots_adjust(top=0.9, bottom=0.05, left=0.03, right=0.97, hspace=0.12)
        pdf.savefig(fig)
        plt.close(fig)

    def idea_curves(self, pdf: PdfPages, setup_id: str) -> None:
        """Write one idea's running-total curves per timeframe, realized after cost and unrealized before cost.

        Args:
            pdf: Open PDF pages file.
            setup_id: Idea identifier.
        """
        s = self.settings
        tfs = self._idea_timeframes(setup_id)
        fig, axes = plt.subplots(3, 3, figsize=PAGE)
        fig.suptitle(
            f"{self._name(setup_id)}: running total in R per timeframe\n"
            "Solid: realized R after cost (one colour per year). Dashed: maximum unrealized R before exit, before cost.",
            fontsize=11,
            weight="bold",
        )
        for ax in axes.ravel():
            ax.axis("off")
        for ax, tf in zip(axes.ravel(), tfs, strict=False):
            ax.axis("on")
            taken = self.taken_by[setup_id, tf]
            total = np.cumsum(taken.near_net.to_numpy())
            best = np.cumsum(taken.mfe_r.to_numpy())
            when = pd.DatetimeIndex(taken.wall)
            held = self._buy_hold_r(taken.stop_points.median())
            ax.plot(held.index, held.to_numpy(), color="#2e7d32", lw=0.9, ls=":")
            ax.plot(when, best, color="#7f7f7f", lw=1.0, ls="--")
            self._plot_by_year(ax, taken, total)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
            ax.axhline(0, color="#555555", lw=0.7)
            ax.set_title(
                f"{tf}: {len(taken)} trades, realized {total[-1]:+.1f} R, max unrealized {best[-1]:+.1f} R",
                fontsize=8,
            )
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
        handles = [
            Line2D([], [], color=YEAR_COLOURS[i], lw=1.3, label=f"realized R after cost, {y}")
            for i, y in enumerate(s.report_years)
        ]
        handles += [
            Line2D(
                [],
                [],
                color="#7f7f7f",
                lw=1.0,
                ls="--",
                label="maximum unrealized R before exit, before cost",
            ),
            Line2D(
                [],
                [],
                color="#2e7d32",
                lw=0.9,
                ls=":",
                label="buy and hold, whole period, before cost; 1R = this timeframe's median stop",
            ),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 0.92))
        pdf.savefig(fig)
        plt.close(fig)

    def idea_all_timeframes(self, pdf: PdfPages, setup_id: str) -> None:
        """Write one idea's running-total curves for all timeframes on one plot.

        Args:
            pdf: Open PDF pages file.
            setup_id: Idea identifier.
        """
        tfs = self._idea_timeframes(setup_id)
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=PAGE)
        fig.suptitle(
            f"{self._name(setup_id)}: all timeframes on one plot, running total in R\n"
            "Realized R after cost, one line per timeframe.",
            fontsize=11,
            weight="bold",
        )
        handles = []
        all_taken = pd.concat([self.taken_by[setup_id, tf] for tf in tfs])
        for index, tf in enumerate(tfs):
            colour = cmap(index % 10)
            taken = self.taken_by[setup_id, tf]
            total = np.cumsum(taken.near_net.to_numpy())
            ax.plot(pd.DatetimeIndex(taken.wall), total, color=colour, lw=1.2)
            handles.append(
                Line2D(
                    [],
                    [],
                    color=colour,
                    lw=1.2,
                    label=f"{tf}: realized {total[-1]:+.1f} R, {len(taken)} trades",
                )
            )
        held = self._buy_hold_r(all_taken.stop_points.median())
        ax.plot(held.index, held.to_numpy(), color="black", lw=1.0, ls=":")
        ax.axhline(0, color="#555555", lw=0.7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.set_ylabel("R")
        ax.grid(alpha=0.25)
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                lw=1.0,
                ls=":",
                label=f"buy and hold, whole period, before cost; 1R = {all_taken.stop_points.median():.1f} pts (median stop)",
            )
        )
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.13, 1, 0.92))
        pdf.savefig(fig)
        plt.close(fig)

    def _buy_hold_r(self, stop_points: float) -> pd.Series:
        """Buy and hold on the same R scale: one R is the stop distance given (points before cost).

        Args:
            stop_points: Stop distance in points that defines one R.

        Returns:
            Buy-and-hold R series on the same scale.
        """
        return self.buy_hold / float(stop_points)

    def _plot_by_year(self, ax: Axes, taken: pd.DataFrame, total: NDArray[Any]) -> None:
        """Draw each report year's running total on the axes.

        Args:
            ax: Axes to draw on.
            taken: Taken trades with a wall-clock time and year.
            total: Running total per taken trade.
        """
        when = pd.DatetimeIndex(taken.wall)
        years = self.settings.report_years
        for i, year in enumerate(years):
            mask = (taken.year == year).to_numpy()
            if mask.any():
                ax.plot(when[mask], total[mask], color=YEAR_COLOURS[i % len(YEAR_COLOURS)], lw=1.3)

    # --- sample orders ----------------------------------------------------------------------------
    def pick_orders(self, setup_id: str) -> list[pd.Series]:
        """Orders chosen by position, not by result: from the middle of each timeframe's trades, per year.

        Args:
            setup_id: Idea identifier.

        Returns:
            The selected orders, one Series per position.
        """
        s = self.settings
        chosen: list[pd.Series] = []
        for year, wanted in s.sample_order.items():
            order = [*wanted, *[tf for tf in s.timeframes if tf not in wanted]]
            used: dict[str, int] = {}
            got = 0
            for _ in range(s.sample_per_year):
                for tf in order:
                    taken = self.taken_by.get((setup_id, tf))
                    if taken is None:
                        continue
                    pool = taken[taken.year == year]
                    if got == s.sample_per_year or len(pool) <= used.get(tf, 0):
                        continue
                    place = (len(pool) // 2 + used.get(tf, 0) * max(len(pool) // 7, 1)) % len(pool)
                    chosen.append(pool.iloc[place])
                    used[tf] = used.get(tf, 0) + 1
                    got += 1
        return chosen

    def ledger_rows(
        self, number: int, setup_id: str, trade: pd.Series
    ) -> tuple[list[dict[str, Any]], str]:
        """The open and close rows of one order, as the trade ledger records them, and its caption.

        Args:
            number: Order number in the report.
            setup_id: Idea identifier.
            trade: Order row to record.

        Returns:
            The ledger rows of the order, and its caption.
        """
        d, tf = int(trade.side), trade.source_timeframe
        i, j = int(trade.sent), int(trade.near_exit)
        entry = float(self.op[i])
        stop, target = entry - d * float(trade.stop_points), float(trade.real_level)
        won, stopped = trade.near_won > 0, trade.near_gross == -1
        kind, reason = (
            ("tp_close", "structure_tp")
            if won
            else (("stop_close", "structure_sl") if stopped else ("eod_close", "session_end"))
        )
        leave = target if won else (stop if stopped else float(self.cl[j]))
        k = int(np.searchsorted(self._feature_stamps, trade.dec.value, side="right")) - 1
        zones = zone_contexts(
            self.feats.iloc[k], [setup_id], {setup_id: [tf]}, "long" if d > 0 else "short"
        )
        opened = {
            "type": "open",
            "position_id": f"p{number}",
            "time": self.bars.index[i],
            "direction": d,
            "price": entry,
            "lots": 1.0,
            "sl_price": stop,
            "tp_price": target,
            "sl_ref": trade.stop_name,
            "tp_ref": trade.real_name,
            "planned_rr": float(trade.real_rr),
            "exit_mode": "structural",
            "primary_idea": setup_id,
            "primary_setup_timeframe": tf,
            "primary_direction": d,
            "entry_ideas": [setup_id],
            "entry_idea_timeframes": {setup_id: [tf]},
            "entry_idea_zones": zones,
            "signal_time": self.bars.index[max(i - 1, 0)],
            "decision_time": self.bars.index[max(i - 1, 0)],
        }
        closed = {
            "type": kind,
            "position_id": f"p{number}",
            "time": self.bars.index[j],
            "direction": d,
            "price": leave,
            "pnl": d * (leave - entry),
            "reason": reason,
        }
        how = "target reached" if won else ("stop hit" if stopped else "closed at day end")
        zone_text = (
            " and ".join(sorted({f"{z['low']:.1f} to {z['high']:.1f}" for z in zones}))
            or "not found"
        )
        caption = (
            f"{self._name(setup_id)} {tf} {'BUY' if d > 0 else 'SELL'}: zone {zone_text}; stop {stop:.1f} ({trade.stop_points:.1f} pts, "
            f"{str(trade.stop_name).split('|')[0]}); target {target:.1f}; reward:risk {trade.real_rr:.1f}; {how}; "
            f"{trade.near_gross:+.2f} R before cost, {trade.near_net:+.2f} R after cost"
        )
        return [opened, closed], caption

    def draw_orders(self) -> tuple[dict[int, Path], dict[int, str], dict[str, list[int]]]:
        """Draw the example order charts as PNG files.

        Returns:
            The PNG path for each order number, its caption, and the page each idea's orders appear on.
        """
        s = self.settings
        rows: list[dict[str, Any]] = []
        captions: dict[int, str] = {}
        pages_of: dict[str, list[int]] = {}
        number = 0
        folder = self.work_dir / "orders_png"
        folder.mkdir(parents=True, exist_ok=True)
        for stale in folder.glob("trade_*.png"):
            stale.unlink()
        for setup_id in s.ideas:
            pages_of[setup_id] = []
            chosen = self.pick_orders(setup_id)
            for place, trade in enumerate(chosen, start=1):
                number += 1
                pair, caption = self.ledger_rows(number, setup_id, trade)
                rows.extend(pair)
                captions[number] = f"Order {place} of {len(chosen)}. {caption}"
                pages_of[setup_id].append(number)
        plot_per_trade_orders(
            self.bars,
            pd.DataFrame(rows),
            folder,
            context_bars=s.context_bars,
            max_charts=len(rows),
            dpi=130,
            lots=1.0,
            contract_size=1.0,
            features=self.feats,
            swing_timeframes=("M1",),
            ema_timeframes=("M1",),
            show_mae_mfe=False,
            entry_idea_plot_config={idea: {"enabled": False} for idea in s.chart_overlays_off},
        )
        files = {int(f.name.split("_")[1]): f for f in folder.glob("trade_*.png")}
        return files, captions, pages_of

    def order_page(self, pdf: PdfPages, path: Path, caption: str) -> None:
        """Write one example order chart, with its caption, to the PDF.

        Args:
            pdf: Open PDF pages file.
            path: PNG chart to place on the page.
            caption: Caption printed under the chart.
        """
        fig = plt.figure(figsize=PAGE)
        fig.text(0.02, 0.985, textwrap.fill(caption, 150), fontsize=8.5, va="top", weight="bold")
        ax = fig.add_axes((0.0, 0.025, 1.0, 0.91))
        ax.imshow(plt.imread(path), interpolation="antialiased")
        ax.axis("off")
        fig.text(
            0.02,
            0.008,
            "Drawn by the project's trade-plot module. Chosen by position in the list of trades, not by result. "
            "The chart's PnL is in points before cost.",
            fontsize=7,
        )
        pdf.savefig(fig, dpi=170)
        plt.close(fig)


def write_report(
    out: Path,
    inputs: ReportInputs,
    work_dir: Path,
    *,
    title: str = "Trade ideas: each idea, each timeframe, alone",
) -> Path:
    """Write the trade-idea PDF. ``work_dir`` receives the sample-order chart images.

    Args:
        out: Output PDF path.
        inputs: Report inputs.
        work_dir: Directory that receives the sample-order chart images.
        title: Report title.

    Returns:
        Path of the written PDF.
    """
    pages = TradeIdeaPages(inputs, work_dir)
    s = inputs.settings
    results, live = inputs.results, inputs.live
    by_year = {y: results[results.year == y] for y in s.report_years}
    positive = {
        y: by_year[y][(by_year[y].net > 0) & (by_year[y].trades >= 30)] for y in s.report_years
    }
    years = list(s.report_years)
    both = (
        sorted(
            set.intersection(
                *(set(zip(positive[y].idea, positive[y].tf, strict=False)) for y in years)
            )
        )
        if years
        else []
    )
    beats = results[(results.low > 0) & (results.trades >= 30)]
    tested = int((results.trades >= 30).sum())
    total_signals, in_trade = int(results.signals.sum()), int(results.in_trade.sum())
    combos = len(results.drop_duplicates(["idea", "tf"]))
    pause_rows = pause_table(live, s, inputs.pause_rules)
    after_rows = after_loss_table(live, s, pages.bt, s.after_loss_windows_minutes)
    print("overlap: signals", inputs.overlap.signals, "moments", inputs.overlap.moments, flush=True)
    files, captions, pages_of = pages.draw_orders()
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        plt.rc_context(
            {
                "font.size": 8,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.alpha": 0.25,
                "figure.facecolor": "white",
            }
        ),
        PdfPages(out) as pdf,
    ):
        pages.front_text(
            pdf, title, combos, positive, both, len(beats), tested, total_signals, in_trade
        )
        pages.overlap_page(pdf)
        pages.pause_page(pdf, pause_rows, after_rows)
        pages.glance_page(pdf)
        for setup_id in s.ideas:
            pages.idea_cover(pdf, setup_id)
            pages.idea_numbers(pdf, setup_id)
            pages.idea_all_timeframes(pdf, setup_id)
            pages.idea_curves(pdf, setup_id)
            for number in pages_of[setup_id]:
                pages.order_page(pdf, files[number], captions[number])
    print("written", out, out.stat().st_size, "bytes", flush=True)
    return out
