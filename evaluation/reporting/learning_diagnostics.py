"""Summarise and plot the training diagnostics of an experiment run across arms and seeds.

Each key of an experiment run writes two per-update tables under its model directory:
``learning_diagnostics.csv`` (rollout reward, constraint ratios, trade-setup and action
statistics) and ``training_log.csv`` (PPO losses, approximate KL, clip fraction and explained
variance). This module reads both, averages each arm over its seeds, and writes the final-window
table and the figures the results chapter reserves for them, including the per-arm
RL action, policy-behaviour and setup-selection panels.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from evaluation.reporting.stage_summary import arm_display_name, arm_rank

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_LEARNING_COLUMNS: dict[str, str] = {
    "no_trade": "trade_setup/no_trade_rate",
    "entropy": "trade_setup/entropy_mean_nats",
    "max_loss_ratio": "constraints/mean_max_loss_ratio",
    "daily_loss_ratio": "constraints/mean_daily_ratio",
    "max_loss_breach": "constraints/mean_max_loss_breach",
    "stop_mean": "action/stop_mean",
    "target_mean": "action/target_mean",
    "risk_mean": "action/risk_mean",
    "exit_mean": "action/exit_mean",
    "reward_mean": "rollout/reward_mean",
}
_TRAINING_COLUMNS: dict[str, str] = {
    "approx_kl": "train/approx_kl",
    "clip_fraction": "train/clip_fraction",
    "explained_variance": "train/explained_variance",
    "value_loss": "train/value_loss",
}
_ACTION_OUTPUTS: dict[str, str] = {
    "stop_mean": "Stop",
    "target_mean": "Target",
    "risk_mean": "Risk",
    "exit_mean": "Exit",
}
_LEGEND_STRIP_INCHES = 0.2
_STEP_LABEL = "Training steps (millions)"
_STATISTIC_LABELS: dict[str, str] = {
    "train/approx_kl": "Approximate KL divergence",
    "train/clip_fraction": "Clipped fraction",
    "train/explained_variance": "Explained variance",
    "train/value_loss": "Value loss",
    "max_loss_ratio": "Share of maximum loss used",
    "daily_loss_ratio": "Share of daily loss used",
}
_IDEA_NAMES: dict[str, str] = {
    "po3": "Power of Three",
    "fvg_retest": "FVG retest",
    "ifvg_retest": "IFVG retest",
    "ifvg_unretested": "Unretested IFVG",
    "order_block": "Order block",
}
_SATURATION_COLUMN = "action/saturation_fraction"
_IDEA_PREFIX = "trade_setup/selected_idea/"
_IDEA_SUFFIX = "_count"
_SETUP_ARM_PREFIX = "setup_"
_PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#000000",  # black
)


def read_run_tables(run_root: Path) -> dict[str, dict[str, Any]]:
    """Read each key's learning diagnostics and PPO training log under one run root.

    Args:
        run_root: Experiment run output directory containing ``runs/attempts``.

    Returns:
        Per key, two lists of per-update rows: ``learning`` and ``training``. Keys without
        both files are absent.
    """
    tables: dict[str, dict[str, Any]] = {}
    for learning in sorted(
        (run_root / "runs" / "attempts").glob("*/attempt1/*/*/model/learning_diagnostics.csv")
    ):
        model_dir = learning.parent
        training = model_dir / "training_log.csv"
        if not training.is_file():
            continue
        key = model_dir.parts[-3]
        tables[key] = {
            "learning": _read_rows(learning),
            "training": _read_rows(training),
            "checkpoints": _checkpoint_steps(model_dir),
        }
    return tables


def final_window_means(
    rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, str],
    *,
    final_steps: int,
) -> dict[str, float | None]:
    """Average each column over the final ``final_steps`` timesteps of one run.

    Args:
        rows: Per-update rows with a ``timestep`` column.
        columns: Mapping from output name to the source column name.
        final_steps: Width of the window ending at the last timestep.

    Returns:
        The mean of each column over the window; ``None`` when the column has no values there.
    """
    if not rows:
        return {name: None for name in columns}
    last = max(float(row["timestep"]) for row in rows if row.get("timestep") is not None)
    window = [
        row
        for row in rows
        if row.get("timestep") is not None and float(row["timestep"]) > last - final_steps
    ]
    means: dict[str, float | None] = {}
    for name, column in columns.items():
        values = [float(row[column]) for row in window if row.get(column) is not None]
        means[name] = sum(values) / len(values) if values else None
    return means


def arm_diagnostics(
    tables: Mapping[str, Mapping[str, Any]],
    *,
    final_steps: int,
) -> list[dict[str, Any]]:
    """Average the final-window diagnostics over seeds for every arm.

    Args:
        tables: Output of :func:`read_run_tables`.
        final_steps: Width of the final window in timesteps.

    Returns:
        One row per arm with each diagnostic averaged over the arm's seeds. Missing values are
        skipped in the average, and the number of seeds used is reported per arm.
    """
    by_arm: dict[str, list[dict[str, float | None]]] = {}
    for key, table in tables.items():
        arm = key.rpartition("__seed")[0]
        learning = final_window_means(table["learning"], _LEARNING_COLUMNS, final_steps=final_steps)
        training = final_window_means(table["training"], _TRAINING_COLUMNS, final_steps=final_steps)
        by_arm.setdefault(arm, []).append({**learning, **training})
    rows: list[dict[str, Any]] = []
    for arm in sorted(by_arm):
        seeds = by_arm[arm]
        row: dict[str, Any] = {"arm": arm, "seeds": len(seeds), "final_steps": final_steps}
        for name in sorted({name for seed in seeds for name in seed}):
            values = [v for seed in seeds if (v := seed.get(name)) is not None]
            row[name] = sum(values) / len(values) if values else None
        rows.append(row)
    return rows


def reward_curves(
    tables: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Return each arm's per-seed rollout reward against timestep for the learning-curve figure.

    Args:
        tables: Output of :func:`read_run_tables`.

    Returns:
        Per arm, one list of ``(timestep, reward_mean)`` points for each seed, keyed by seed.
    """
    curves: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for key, table in tables.items():
        arm = key.rpartition("__seed")[0]
        points = [
            (float(row["timestep"]), float(row["rollout/reward_mean"]))
            for row in table["learning"]
            if row.get("timestep") is not None and row.get("rollout/reward_mean") is not None
        ]
        curves.setdefault(arm, {})[key] = points
    return curves


def write_figures(tables: Mapping[str, Mapping[str, Any]], out_dir: Path) -> list[Path]:
    """Write the learning-curve, optimisation-health, loss-limit and setup figures as PNG files.

    Args:
        tables: Output of :func:`read_run_tables`.
        out_dir: Directory that receives the PNG files.

    Returns:
        The paths written, in order.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    curves = reward_curves(tables)
    fig, axes = plt.subplots(
        1, max(len(curves), 1), figsize=(3.4 * max(len(curves), 1), 3.6), squeeze=False, sharey=True
    )
    for index, (arm, seeds) in enumerate(
        sorted(curves.items(), key=lambda item: arm_rank(item[0]))
    ):
        axis = axes[0][index]
        _plot_band(
            axis,
            seeds,
            color=_PALETTE[index % len(_PALETTE)],
            label="Mean over seeds",
            seed_colours=_seed_colours(tables),
        )
        for step in sorted({s for key in seeds for s in tables[key].get("checkpoints", [])}):
            axis.axvline(step, color="grey", linewidth=0.5, alpha=0.4)
        axis.set_title(arm_display_name(arm), fontsize=9)
        axis.set_xlabel(_STEP_LABEL, fontsize=8)
        _millions(axis)
        if index == 0:
            axis.set_ylabel("Mean rollout reward (training scale)", fontsize=8)
    path = out_dir / "rl_learning_curves.png"
    _seed_legend(fig, tables, "Mean over seeds")
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    written.append(path)

    for name, columns in (
        ("rl_optimisation_health.png", list(_TRAINING_COLUMNS.values())),
        ("rl_constraint_use.png", ["max_loss_ratio", "daily_loss_ratio"]),
    ):
        fig, axes = plt.subplots(len(columns), 1, figsize=(8, 2.2 * len(columns)), sharex=True)
        for axis, column in zip(axes, columns, strict=True):
            source = column if column in _TRAINING_COLUMNS.values() else _LEARNING_COLUMNS[column]
            table_name = "training" if column in _TRAINING_COLUMNS.values() else "learning"
            for table in tables.values():
                points = [
                    (float(row["timestep"]), float(row[source]))
                    for row in table[table_name]
                    if row.get("timestep") is not None and row.get(source) is not None
                ]
                if points:
                    xs, ys = zip(*points, strict=True)
                    axis.plot(xs, ys, linewidth=0.6, alpha=0.5)
            axis.set_ylabel(_STATISTIC_LABELS.get(column, column), fontsize=8)
            _millions(axis)
        axes[-1].set_xlabel(_STEP_LABEL)
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    arms = _setup_arms(tables)
    action_lines = [
        (label, _PALETTE[index], _arm_series(tables, _column_value(_LEARNING_COLUMNS[name])))
        for index, (name, label) in enumerate(_ACTION_OUTPUTS.items())
    ]
    policy_rows = [
        (ylabel, [(ylabel, _PALETTE[0], _arm_series(tables, _column_value(column)))])
        for column, ylabel in (
            (_LEARNING_COLUMNS["no_trade"], "No-trade share"),
            (_SATURATION_COLUMN, "Outputs at a bound (share)"),
            (_LEARNING_COLUMNS["entropy"], "Setup entropy (nats)"),
        )
    ]
    idea_columns = _idea_columns(tables)
    idea_lines = [
        (
            _idea_name(column),
            _PALETTE[index % len(_PALETTE)],
            _arm_series(
                tables,
                partial(_idea_share, column=column, idea_columns=idea_columns),
            ),
        )
        for index, column in enumerate(idea_columns)
    ]
    written.append(
        _write_setup_grid(
            plt,
            out_dir / "rl_action_outputs.png",
            arms,
            [("Action output mean (raw units)", action_lines)],
        )
    )
    written.append(
        _write_setup_grid(
            plt,
            out_dir / "rl_policy_behaviour.png",
            arms,
            policy_rows,
            seed_colours=_seed_colours(tables),
        )
    )
    written.append(
        _write_setup_grid(
            plt,
            out_dir / "rl_setup_selection.png",
            arms,
            [("Share of selected trades", idea_lines)],
        )
    )
    return written


def write_run_diagnostics(run_root: Path, out_dir: Path, *, final_steps: int) -> list[Path]:
    """Write the final-window table and the figures for one experiment run.

    Args:
        run_root: Experiment run output directory.
        out_dir: Directory that receives the CSV table and PNG figures.
        final_steps: Width of the final window in timesteps.

    Returns:
        The paths written: the table first, then the figures.
    """
    tables = read_run_tables(run_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / f"learning_diagnostics_final_{final_steps}.csv"
    rows = arm_diagnostics(tables, final_steps=final_steps)
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return [table_path, *write_figures(tables, out_dir)]


def _idea_name(column: str) -> str:
    """Return the display name of a setup family from its count column.

    Args:
        column: Column such as ``trade_setup/selected_idea/fvg_retest_count``.

    Returns:
        The setup family's display name.
    """
    key = column.removeprefix(_IDEA_PREFIX).removesuffix(_IDEA_SUFFIX)
    return _IDEA_NAMES.get(key, key.replace("_", " ").capitalize())


def _millions(axis: Axes) -> None:
    """Show an x axis of timesteps in millions instead of a ``1e6`` offset.

    Args:
        axis: Axes whose x ticks are timesteps.
    """
    from matplotlib.ticker import FuncFormatter

    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:g}"))


def _arm_name(key: str) -> str:
    """Return the arm name of a seed key such as ``setup_m1__seed42``.

    Args:
        key: Seed key of the form ``<arm>__seed<N>``.

    Returns:
        The arm part of the key.
    """
    return key.rpartition("__seed")[0]


def _seed_of(key: str) -> int:
    """Return the seed of a seed key such as ``setup_m1__seed42``.

    Args:
        key: Seed key of the form ``<arm>__seed<N>``.

    Returns:
        The seed number.
    """
    return int(key.rpartition("__seed")[2])


def _seed_colours(tables: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Give every seed key a colour by its seed, the same in every arm and panel.

    Args:
        tables: Output of :func:`read_run_tables`.

    Returns:
        Seed key to colour; seeds beyond the palette repeat it from the start.
    """
    seeds = sorted({_seed_of(key) for key in tables})
    by_seed = {seed: _PALETTE[index % (len(_PALETTE) - 1)] for index, seed in enumerate(seeds)}
    return {key: by_seed[_seed_of(key)] for key in tables}


def _seed_legend(fig: Any, tables: Mapping[str, Mapping[str, Any]], mean_label: str) -> None:
    """Add one shared legend below the panels and lay the figure out around it.

    The legend holds a line per seed and the black mean line. The panels are laid out above a
    strip just tall enough for the legend, so no gap is left between them.

    Args:
        fig: Figure that receives the legend; its layout is set here.
        tables: Output of :func:`read_run_tables`.
        mean_label: Legend text of the mean line.
    """
    from matplotlib.lines import Line2D

    colour_of_seed = {_seed_of(key): colour for key, colour in _seed_colours(tables).items()}
    handles = [
        Line2D([], [], color=colour_of_seed[seed], linewidth=1.0, label=f"Seed {seed}")
        for seed in sorted(colour_of_seed)
    ]
    handles.append(Line2D([], [], color="black", linewidth=1.6, label=mean_label))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        fontsize=7,
        frameon=False,
        borderaxespad=0.1,
    )
    fig.tight_layout(rect=(0, _LEGEND_STRIP_INCHES / fig.get_figheight(), 1, 1))


def _setup_arms(tables: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return the sorted setup arms present in the tables; the price-only control is excluded.

    Args:
        tables: Output of :func:`read_run_tables`.

    Returns:
        Arm names starting with the setup prefix, in the study order.
    """
    return sorted(
        {_arm_name(key) for key in tables if _arm_name(key).startswith(_SETUP_ARM_PREFIX)},
        key=arm_rank,
    )


def _column_value(column: str) -> Callable[[Mapping[str, Any]], float | None]:
    """Return a reader of one column from a learning row.

    Args:
        column: Source column name.

    Returns:
        A function giving the row's value in that column, or ``None`` when it is empty.
    """
    return lambda row: row.get(column)


def _idea_columns(tables: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return the per-idea selected-trade count columns present in the learning tables.

    Args:
        tables: Output of :func:`read_run_tables`.

    Returns:
        Columns ``trade_setup/selected_idea/<idea>_count`` in ascending order.
    """
    columns = {
        column for table in tables.values() for row in table["learning"][:1] for column in row
    }
    return sorted(
        column
        for column in columns
        if column.startswith(_IDEA_PREFIX) and column.endswith(_IDEA_SUFFIX)
    )


def _idea_share(
    row: Mapping[str, Any], *, column: str, idea_columns: Sequence[str]
) -> float | None:
    """Return one setup idea's share of the trades selected within one update window.

    Args:
        row: One per-update learning row.
        column: The idea's selected-trade count column.
        idea_columns: Every idea's count column; their sum is the denominator.

    Returns:
        The idea's count divided by the summed counts, or ``None`` when the cell is empty or
        the window selected no trade.
    """
    count = row.get(column)
    total = sum(float(row.get(name) or 0.0) for name in idea_columns)
    if count is None or total <= 0:
        return None
    return float(count) / total


def _arm_series(
    tables: Mapping[str, Mapping[str, Any]],
    value: Callable[[Mapping[str, Any]], float | None],
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Collect each setup arm's per-seed ``(timestep, value)`` points for a band figure.

    Args:
        tables: Output of :func:`read_run_tables`.
        value: Reads the plotted value from one learning row; ``None`` skips the row.

    Returns:
        Per setup arm, per seed key, the points in row order.
    """
    series: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for key, table in tables.items():
        arm = _arm_name(key)
        if not arm.startswith(_SETUP_ARM_PREFIX):
            continue
        points = [
            (float(row["timestep"]), measure)
            for row in table["learning"]
            if row.get("timestep") is not None and (measure := value(row)) is not None
        ]
        series.setdefault(arm, {})[key] = points
    return series


def _band_summary(
    seeds: Mapping[str, Sequence[tuple[float, float]]],
) -> list[tuple[float, float, float, float]]:
    """Summarise the seeds of one arm as mean, minimum and maximum per timestep.

    Args:
        seeds: Per seed key, its ``(timestep, value)`` points.

    Returns:
        ``(timestep, mean, minimum, maximum)`` rows in ascending timestep order.
    """
    by_step: dict[float, list[float]] = {}
    for points in seeds.values():
        for step, value in points:
            by_step.setdefault(step, []).append(value)
    return [
        (step, sum(values) / len(values), min(values), max(values))
        for step, values in sorted(by_step.items())
    ]


def _plot_band(
    axis: Axes,
    seeds: Mapping[str, Sequence[tuple[float, float]]],
    *,
    color: str,
    label: str,
    seed_colours: Mapping[str, str] | None = None,
) -> None:
    """Draw the seed mean as a line, with the seeds as a shaded range or as coloured lines.

    Args:
        axis: Matplotlib axes to draw on.
        seeds: Per seed key, its ``(timestep, value)`` points; empty draws nothing.
        color: Line and band colour.
        label: Legend label of the line.
        seed_colours: Colour per seed key. When given, each seed is drawn as its own line, the
            mean is black, and no range is shaded.
    """
    summary = _band_summary(seeds)
    if not summary:
        return
    steps, means, lows, highs = zip(*summary, strict=True)
    if seed_colours is not None:
        for key, points in seeds.items():
            if points:
                xs, ys = zip(*points, strict=True)
                axis.plot(xs, ys, color=seed_colours[key], linewidth=0.6, alpha=0.8)
        axis.plot(steps, means, color="black", linewidth=1.4, label=label)
        return
    axis.plot(steps, means, color=color, linewidth=1.0, label=label)
    axis.fill_between(steps, lows, highs, color=color, alpha=0.2, linewidth=0)


_BandLine = tuple[str, str, Mapping[str, Mapping[str, Sequence[tuple[float, float]]]]]


def _write_setup_grid(
    plt: ModuleType,
    path: Path,
    arms: Sequence[str],
    rows: Sequence[tuple[str, Sequence[_BandLine]]],
    *,
    seed_colours: Mapping[str, str] | None = None,
) -> Path:
    """Write a grid of band panels with one row per quantity and one column per setup arm.

    Args:
        plt: The ``matplotlib.pyplot`` module, already set to the Agg backend.
        path: PNG file to write.
        arms: Setup arm names, one column each.
        rows: Per row, its y-axis label and the ``(label, colour, series)`` lines drawn in
            each of its panels.
        seed_colours: Colour per seed key. When given, every panel draws its seeds as coloured
            lines under one shared legend instead of a shaded range; use it for rows that hold
            one line per panel.

    Returns:
        The path written.
    """
    columns = max(len(arms), 1)
    fig, axes = plt.subplots(
        len(rows),
        columns,
        figsize=(3.6 * columns, 2.4 * len(rows)),
        squeeze=False,
        sharex=True,
        sharey="row",
    )
    for row_index, (ylabel, lines) in enumerate(rows):
        for column_index, arm in enumerate(arms):
            axis = axes[row_index][column_index]
            for label, color, series in lines:
                _plot_band(
                    axis, series.get(arm, {}), color=color, label=label, seed_colours=seed_colours
                )
            if axis.get_lines() and seed_colours is None:
                axis.legend(fontsize=6)
            if row_index == 0:
                axis.set_title(arm_display_name(arm), fontsize=9)
            if column_index == 0:
                axis.set_ylabel(ylabel, fontsize=8)
            if row_index == len(rows) - 1:
                axis.set_xlabel(_STEP_LABEL, fontsize=8)
            _millions(axis)
    if seed_colours is not None:
        _seed_legend(fig, {key: {} for key in seed_colours}, "Mean over seeds")
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


def _read_rows(path: Path) -> list[dict[str, float | None]]:
    """Read a CSV file into rows of floats, with empty cells as ``None``.

    Args:
        path: CSV file with a header line.

    Returns:
        One mapping per data row from column name to float or ``None``.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {
                column: (None if value in ("", None) else float(value))
                for column, value in row.items()
                if column is not None  # extra cells beyond the header are not data
            }
            for row in csv.DictReader(handle)
        ]


def _checkpoint_steps(model_dir: Path) -> list[int]:
    """Return the timesteps of the periodic checkpoints saved in a model directory.

    Args:
        model_dir: Model directory holding ``ppo_ckpt_<steps>_steps.zip`` files.

    Returns:
        The checkpoint timesteps in ascending order; empty when there are none.
    """
    steps: list[int] = []
    for path in model_dir.glob("ppo_ckpt_*_steps.zip"):
        parts = path.name.split("_")
        if len(parts) >= 3 and parts[2].isdigit():
            steps.append(int(parts[2]))
    return sorted(steps)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: write one experiment run's diagnostics table and figures.

    Args:
        argv: Command-line arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status, ``0`` on success.
    """
    parser = argparse.ArgumentParser(description="Write one experiment run's training diagnostics.")
    parser.add_argument("run_root", type=Path, help="experiment run output directory")
    parser.add_argument("out_dir", type=Path, help="directory that receives the outputs")
    parser.add_argument(
        "--final-steps", type=int, default=500_000, help="final window in timesteps"
    )
    arguments = parser.parse_args(argv)
    for path in write_run_diagnostics(
        arguments.run_root, arguments.out_dir, final_steps=arguments.final_steps
    ):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
