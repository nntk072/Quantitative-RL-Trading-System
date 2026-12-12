"""Normaliser drift panels: the largest out-of-train ``|z|`` per feature, one panel per arm.

Input frames come from a per-feature drift audit (one row per feature with a deviation
maximum). The figure ranks features within each frame, so a panel shows which inputs
dominate that arm's observations and nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    LABEL_SIZE,
    OKABE_ITO,
    TICK_SIZE,
    figure_size,
    figure_style,
)
from evaluation.plotting.shared.labels import display_label


@figure_style
def plot_top_drift(
    frames: Mapping[str, pd.DataFrame],
    *,
    title: str,
    xlabel: str,
    feature_col: str = "feature",
    value_col: str = "dev_max",
    top_n: int = 12,
) -> Figure:
    """One horizontal bar panel per frame, showing the ``top_n`` largest deviation maxima.

    Args:
        frames: Per-arm tables, keyed by arm label, each with the feature and value columns.
        title: Figure title.
        xlabel: Label of the value axis.
        feature_col: Column holding feature names.
        value_col: Column holding the deviation maximum for each feature.
        top_n: Largest deviations shown per panel.

    Returns:
        The figure.

    Raises:
        ValueError: If a frame lacks the feature or value column, or ``top_n`` is below one.
    """
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")
    for name, frame in frames.items():
        missing = {feature_col, value_col} - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
    with plt.rc_context(FIGURE_RC):
        fig, axes = plt.subplots(
            len(frames), 1, figsize=figure_size(9.5, 3.4 * len(frames)), squeeze=False
        )
        for ax, (name, frame) in zip(axes[:, 0], frames.items(), strict=True):
            top = frame.nlargest(top_n, value_col).sort_values(value_col)
            ax.barh(
                [display_label(str(name)) for name in top[feature_col]],
                top[value_col].to_numpy(dtype=float),
                color=OKABE_ITO[0],
            )
            ax.set_title(display_label(name), fontsize=TICK_SIZE, loc="left")
            ax.set_xlabel(xlabel)
            ax.tick_params(axis="y", labelsize=8)
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig
