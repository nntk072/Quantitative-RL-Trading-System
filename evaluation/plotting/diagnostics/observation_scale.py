"""Observation scale figure: dominant columns and raw-scale columns from the observation audit table."""

from __future__ import annotations

from collections.abc import Sequence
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

_REQUIRED = ("column", "train_median_abs", "dev_max_abs", "dev_sq_share")


@figure_style
def plot_observation_scale(
    table: pd.DataFrame,
    out_path: Path | str,
    *,
    top_n: int = 20,
    raw_scale_median_abs: float = 100.0,
    informational_abs: float = 20.0,
    dominant_share_max: float = 0.10,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
) -> list[Path]:
    """Plot the largest deviation-share columns, and every column's train scale against its dev peak.

    The left panel shows the ``top_n`` columns by share of deviation sum of squares, with the
    dominance limit. The right panel plots each column's training median ``|x|`` against its dev
    maximum ``|x|``, with the raw-scale and informational limits.

    Args:
        table: Output of ``features.pipeline.observation_audit.observation_scale_table``.
        out_path: Output path; the suffix is replaced per format.
        top_n: Number of columns in the left panel.
        raw_scale_median_abs: Training median ``|x|`` above which a column counts as raw scale.
        informational_abs: Dev ``|x|`` level drawn as the informational limit.
        dominant_share_max: Share of deviation sum of squares above which a column dominates.
        formats: Subset of ``("png", "pdf", "svg")``.
        dpi: Resolution for raster output.

    Returns:
        The written paths.

    Raises:
        ValueError: If a required column is missing or the table is empty.
    """
    missing = [name for name in _REQUIRED if name not in table.columns]
    if missing:
        raise ValueError(f"observation table is missing columns: {missing}")
    if table.empty:
        raise ValueError("observation table has no columns to plot")
    top = table.nlargest(top_n, "dev_sq_share").iloc[::-1]
    with plt.rc_context(FIGURE_RC):
        fig, (ax_bar, ax_sc) = plt.subplots(
            1, 2, figsize=figure_size(11.0, 5.2), gridspec_kw={"width_ratios": [1.1, 1.0]}
        )
        ax_bar.barh(
            [display_label(str(column)) for column in top["column"]],
            top["dev_sq_share"],
            color=OKABE_ITO[5],
        )
        ax_bar.axvline(
            dominant_share_max,
            color=OKABE_ITO[3],
            linestyle="--",
            label=f"dominance limit {dominant_share_max:.2f}",
        )
        ax_bar.set_xlabel("Share of deviation sum of squares")
        ax_bar.set_title(f"Top {len(top)} columns by deviation share")
        ax_bar.legend(loc="lower right", fontsize=NOTE_SIZE)
        ax_sc.scatter(
            table["train_median_abs"].clip(lower=1e-6),
            table["dev_max_abs"].clip(lower=1e-6),
            s=10,
            color=OKABE_ITO[0],
            alpha=0.6,
        )
        ax_sc.set_xscale("log")
        ax_sc.set_yscale("log")
        ax_sc.axvline(
            raw_scale_median_abs,
            color=OKABE_ITO[3],
            linestyle="--",
            label=f"raw-scale limit {raw_scale_median_abs:g}",
        )
        ax_sc.axhline(
            informational_abs,
            color=OKABE_ITO[1],
            linestyle=":",
            label=f"informational {informational_abs:g}",
        )
        has_zero = bool((table[["train_median_abs", "dev_max_abs"]] <= 0).any().any())
        ax_sc.set_xlabel("Train median |x|" + (" (zeros shown at 1e-6)" if has_zero else ""))
        ax_sc.set_ylabel("Dev max |x|")
        ax_sc.set_title(f"All {len(table)} observation columns")
        ax_sc.legend(loc="upper left", fontsize=NOTE_SIZE)
        return save_figure(fig, out_path, formats=formats, dpi=dpi)


__all__ = ["plot_observation_scale"]
