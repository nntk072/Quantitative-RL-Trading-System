"""Summarise and plot the training diagnostics of an experiment run across arms and seeds.

Each key of an experiment run writes two per-update tables under its model directory:
``learning_diagnostics.csv`` (rollout reward, constraint ratios, trade-setup and action
statistics) and ``training_log.csv`` (PPO losses, approximate KL, clip fraction and explained
variance). This module reads both, averages each arm over its seeds, and writes the final-window
table and the three figures the results chapter reserves for them.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_LEARNING_COLUMNS: dict[str, str] = {
    "no_trade": "trade_setup/no_trade_rate",
    "entropy": "trade_setup/entropy_mean_nats",
    "max_loss_ratio": "constraints/mean_max_loss_ratio",
    "daily_loss_ratio": "constraints/mean_daily_ratio",
    "max_loss_breach": "constraints/mean_max_loss_breach",
    "stop_mean": "action/stop_mean",
    "target_mean": "action/target_mean",
    "risk_mean": "action/risk_mean",
    "reward_mean": "rollout/reward_mean",
}
_TRAINING_COLUMNS: dict[str, str] = {
    "approx_kl": "train/approx_kl",
    "clip_fraction": "train/clip_fraction",
    "explained_variance": "train/explained_variance",
    "value_loss": "train/value_loss",
}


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
    """Write the learning-curve, optimisation-health and loss-limit figures as PNG files.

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
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm, seeds in sorted(curves.items()):
        for key, points in sorted(seeds.items()):
            if points:
                xs, ys = zip(*sorted(points), strict=True)
                ax.plot(
                    xs,
                    ys,
                    linewidth=0.8,
                    alpha=0.6,
                    label=f"{arm} seed {key.rpartition('__seed')[2]}",
                )
        for key in seeds:
            for step in tables[key].get("checkpoints", []):
                ax.axvline(step, color="grey", linewidth=0.4, alpha=0.3)
    ax.set_xlabel("timestep")
    ax.set_ylabel("rollout reward mean")
    ax.legend(fontsize=6, ncol=2)
    path = out_dir / "rl_learning_curves.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    for name, columns, ylabel in (
        ("rl_optimisation_health.png", list(_TRAINING_COLUMNS.values()), "PPO update statistic"),
        ("rl_constraint_use.png", ["max_loss_ratio", "daily_loss_ratio"], "loss-limit ratio"),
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
            axis.set_ylabel(source, fontsize=7)
        axes[-1].set_xlabel("timestep")
        fig.suptitle(ylabel, fontsize=9)
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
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
