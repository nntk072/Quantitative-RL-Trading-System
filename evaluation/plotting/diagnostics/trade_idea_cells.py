"""Trade-idea cell figure: net R per cell at 1x cost against stressed cost, with the gate verdict."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.candidate_expectancy import net_name
from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
    save_figure,
)


@figure_style
def plot_cell_expectancy(
    cells: pd.DataFrame,
    out_path: Path | str,
    *,
    min_cell_n: int,
    stress_multiplier: float,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
) -> list[Path]:
    """Scatter each cell's net R at 1x cost against its stressed net R.

    Cells below ``min_cell_n`` trades are drawn hollow and grey. Cells the gate passes are
    green; the rest are vermillion. Points above both zero lines are the gate's pass region.

    Args:
        cells: Output of ``evaluation.trade_ideas.gate.cell_gate`` (columns ``n``, ``net_r``,
            the stressed column, and ``pass``).
        out_path: Output path; the suffix is replaced per format.
        min_cell_n: Minimum trades for a cell to count as eligible.
        stress_multiplier: Cost multiplier used for the stressed column.
        formats: Subset of ``("png", "pdf", "svg")``.
        dpi: Resolution for raster output.

    Returns:
        The written paths.

    Raises:
        ValueError: If a required column is missing.
    """
    stressed = f"{net_name(stress_multiplier)}_r"
    missing = sorted({"n", "net_r", stressed, "pass"} - set(cells.columns))
    if missing:
        raise ValueError(f"cells are missing columns: {missing}")
    eligible = cells["n"] >= min_cell_n
    passing = eligible & cells["pass"].astype(bool)
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(6.4, 4.6))
        ax.axhline(0.0, color="#777777", linewidth=0.8)
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ineligible = cells[~eligible]
        ax.scatter(
            ineligible["net_r"],
            ineligible[stressed],
            s=18,
            facecolors="none",
            edgecolors="#999999",
            label=f"n < {min_cell_n} (not eligible)",
        )
        failing = cells[eligible & ~passing]
        ax.scatter(
            failing["net_r"],
            failing[stressed],
            s=24,
            color=OKABE_ITO[3],
            label="eligible, gate fail",
        )
        ax.scatter(
            cells.loc[passing, "net_r"],
            cells.loc[passing, stressed],
            s=30,
            color=OKABE_ITO[2],
            label="eligible, gate pass",
        )
        ax.set_xlabel("Net R per trade, 1x cost")
        ax.set_ylabel(f"Net R per trade, {stress_multiplier:g}x cost")
        ax.set_title(
            f"Trade-idea cells: {int(passing.sum())} pass of {int(eligible.sum())} eligible "
            f"({len(cells)} cells)"
        )
        ax.legend(loc="best", fontsize=NOTE_SIZE)
        return save_figure(fig, out_path, formats=formats, dpi=dpi)


__all__ = ["plot_cell_expectancy"]
