"""Cross-arm PPO learning comparison, reward components, and trade-setup selection shares.

Single-run PPO diagnostics (losses, KL and clip, entropy and explained variance, learning
rate, mode means) are already rendered by ``training_curves``; this module adds the views
that need more than one run, the per-checkpoint reward parts, and the trade-setup choices.
It also finds each arm's artifacts inside a finished training run directory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    DENSE_SIZE,
    FIGURE_RC,
    LABEL_SIZE,
    NOTE_SIZE,
    OKABE_ITO,
    TICK_SIZE,
    figure_size,
    figure_style,
)
from evaluation.plotting.shared.labels import display_label


@dataclass(frozen=True)
class ArmArtifacts:
    """Files one finished training run wrote; a field is None when the run did not write it."""

    equity: Path | None
    training_log: Path | None
    dashboard: Path | None
    diagnostics: Path | None
    ppo_log: Path | None


def find_arm_artifacts(run_dir: Path | str) -> ArmArtifacts:
    """Locate one arm's equity, training log, dashboard and PPO diagnostics below ``run_dir``.

    Callers skip the figures whose file is None instead of failing the whole render.

    Args:
        run_dir: Run directory of one arm.

    Returns:
        The arm's artifact paths, with None for any file not found.
    """
    root = Path(run_dir)

    def first(pattern: str) -> Path | None:
        """Return the first file under the run matching the pattern, or None.

        Args:
            pattern: Glob pattern searched recursively under the run.

        Returns:
            The first match in sorted order, or None.
        """
        return next(iter(sorted(root.rglob(pattern))), None)

    return ArmArtifacts(
        equity=first("training/equity.csv"),
        training_log=first("training_log.json"),
        dashboard=first("model/dashboard_log.csv"),
        diagnostics=first("model/learning_diagnostics.csv"),
        ppo_log=first("model/training_log.csv"),
    )


@figure_style
def plot_learning_curves_by_arm(
    curves: Mapping[str, pd.DataFrame],
    *,
    title: str,
    timestep_col: str = "timestep",
    value_col: str = "rollout/reward_mean",
    value_label: str = "rollout reward mean",
) -> Figure:
    """Overlay one curve per arm of ``value_col`` against completed training timesteps.

    Rows with a missing timestep or value are dropped per arm, so an arm with an empty
    column shows as an empty line. An arm without ``value_col`` at all (for example a
    price-only run with no trade-setup head) is left out; the call raises only when no arm
    has the column.

    Args:
        curves: Mapping from arm label to that arm's training table.
        title: Figure title.
        timestep_col: Column with completed training timesteps.
        value_col: Column plotted against timesteps.
        value_label: Y-axis label.

    Returns:
        The figure.

    Raises:
        ValueError: If none of the arms has ``value_col``.
    """
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(8.4, 4.4))
        plotted = {label: frame for label, frame in curves.items() if value_col in frame.columns}
        if not plotted:
            raise ValueError(f"none of the arms has the column {value_col!r}")
        for index, (label, frame) in enumerate(plotted.items()):
            clean = frame[[timestep_col, value_col]].dropna()
            ax.plot(
                clean[timestep_col],
                clean[value_col],
                color=OKABE_ITO[index % 8],
                marker="o",
                ms=2.5,
                label=display_label(label),
            )
        ax.axhline(0.0, color="#777777", linewidth=0.8)
        ax.set_xlabel("training timestep")
        ax.set_ylabel(value_label)
        ax.set_title(title)
        ax.legend(fontsize=NOTE_SIZE)
    return fig


@figure_style
def plot_reward_components(
    panels: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    title: str,
    timestep_col: str = "timestep",
) -> Figure:
    """Plot the per-checkpoint reward components against timestep, one panel per arm on shared axes.

    Only the requested ``columns`` present in a panel's frame are drawn in that panel.

    Args:
        panels: Training table for each arm, keyed by arm label.
        columns: Reward component columns to draw.
        title: Figure title.
        timestep_col: Column with completed training timesteps.

    Returns:
        The figure.

    Raises:
        ValueError: When no panel has any of the requested columns.
    """
    if not any(column in frame.columns for frame in panels.values() for column in columns):
        raise ValueError(f"none of the requested reward columns are present: {list(columns)}")
    with plt.rc_context(FIGURE_RC):
        fig, axes = plt.subplots(
            1, len(panels), figsize=figure_size(5.2 * len(panels), 4.2), sharey=True, squeeze=False
        )
        for ax, (label, frame) in zip(axes[0], panels.items(), strict=True):
            for index, column in enumerate(columns):
                if column not in frame.columns:
                    continue
                ax.plot(
                    frame[timestep_col],
                    frame[column].to_numpy(dtype=float),
                    color=OKABE_ITO[index % 8],
                    marker="o",
                    ms=3,
                    label=display_label(column),
                )
            ax.axhline(0.0, color="#777777", linewidth=0.8)
            ax.set_title(display_label(label), fontsize=TICK_SIZE)
            ax.set_xlabel("training timestep")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=DENSE_SIZE)
        axes[0][0].set_ylabel("reward part per 1k steps")
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig


@figure_style
def plot_selection_shares(
    panels: Mapping[str, pd.DataFrame],
    *,
    prefix: str,
    title: str,
    timestep_col: str = "timestep",
) -> Figure:
    """Stacked shares of the choices named ``prefix<choice>_count``, one panel per arm.

    Each checkpoint's shares sum to one; checkpoints with no counts at all are left out.

    Args:
        panels: Mapping from arm label to that arm's checkpoint table.
        prefix: Column prefix of the choice counts, which end in _count.
        title: Figure title.
        timestep_col: Column with completed training timesteps.

    Returns:
        The figure.

    Raises:
        ValueError: If a panel has no ``prefix`` columns ending in ``_count``.
    """
    suffix = "_count"
    choice_columns: dict[str, list[str]] = {}
    for label, frame in panels.items():
        columns = sorted(c for c in frame.columns if c.startswith(prefix) and c.endswith(suffix))
        if not columns:
            raise ValueError(f"{label}: no columns start with {prefix!r} and end with {suffix!r}")
        choice_columns[label] = columns
    with plt.rc_context(FIGURE_RC):
        fig, axes = plt.subplots(
            1, len(panels), figsize=figure_size(5.4 * len(panels), 3.8), sharey=True, squeeze=False
        )
        for ax, (label, frame) in zip(axes[0], panels.items(), strict=True):
            columns = choice_columns[label]
            counts = frame[columns].to_numpy(dtype=float)
            totals = counts.sum(axis=1)
            keep = totals > 0
            shares = counts[keep] / totals[keep, None]
            names = [column[len(prefix) : -len(suffix)] for column in columns]
            ax.stackplot(
                frame[timestep_col].to_numpy()[keep],
                shares.T,
                labels=[display_label(name) for name in names],
                colors=[OKABE_ITO[i % 8] for i in range(len(names))],
                alpha=0.9,
            )
            ax.set_ylim(0.0, 1.0)
            ax.set_title(display_label(label), fontsize=TICK_SIZE)
            ax.set_xlabel("training timestep")
            ax.legend(fontsize=DENSE_SIZE, loc="upper left")
        axes[0][0].set_ylabel("share of selections")
        fig.suptitle(title, fontsize=LABEL_SIZE)
    return fig
