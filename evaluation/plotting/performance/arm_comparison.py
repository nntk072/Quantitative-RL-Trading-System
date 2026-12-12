"""Arm comparison figure: each arm's equity normalised to its start, labelled with its gate status."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
    save_figure,
)
from evaluation.plotting.shared.labels import display_label


def normalised_equity(equity: pd.Series) -> pd.Series:
    """Return the equity divided by its first value, dropping missing points.

    Args:
        equity: Equity series in currency, indexed by time.

    Returns:
        The series starting at 1.0.

    Raises:
        ValueError: If there is no usable first value, or it is zero.
    """
    clean = equity.dropna().astype(float)
    if clean.empty or clean.iloc[0] == 0:
        raise ValueError("equity has no usable starting value")
    return clean / clean.iloc[0]


@figure_style
def plot_arm_comparison(
    arms: Mapping[str, pd.Series],
    statuses: Mapping[str, str],
    out_path: Path | str,
    *,
    title: str = "Equity by arm",
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
) -> list[Path]:
    """Overlay each arm's normalised equity. Arms whose status does not start with ``PASS`` are dashed.

    The legend shows each arm's status and its total change over the plotted period. The
    caller chooses the period and the status source; this function only draws what it is given.

    Args:
        arms: Equity series per arm name, in currency and indexed by time.
        statuses: Gate status per arm name, such as ``PASS_ACTIVE`` or ``FAIL_SURVIVAL``.
        out_path: Output path; the suffix is replaced per format.
        title: Figure title.
        formats: Subset of ``("png", "pdf", "svg")``.
        dpi: Resolution for raster output.

    Returns:
        The written paths.

    Raises:
        ValueError: If no arms are given, or an arm has no status or no usable equity.
    """
    if not arms:
        raise ValueError("no arms to compare")
    missing = [name for name in arms if name not in statuses]
    if missing:
        raise ValueError(f"arms without a status: {missing}")
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.2, 4.8))
        ax.axhline(1.0, color="#999999", linewidth=0.8)
        for index, (name, equity) in enumerate(arms.items()):
            norm = normalised_equity(equity)
            status = statuses[name]
            change = float(norm.iloc[-1]) - 1.0
            ax.plot(
                norm.index,
                norm.to_numpy(),
                color=OKABE_ITO[index % len(OKABE_ITO)],
                linestyle="-" if status.startswith("PASS") else "--",
                label=f"{name} ({display_label(status)}, {change:+.1%})",
            )
        ax.set_ylabel("Equity / starting equity")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=NOTE_SIZE)
        fig.autofmt_xdate()
        return save_figure(fig, out_path, formats=formats, dpi=dpi)


__all__ = ["normalised_equity", "plot_arm_comparison"]
