"""Plot equity by stage across arms and seeds, with per-stage toggles and seed means.

Each run directory keeps one equity curve per stage in ``training/``, ``validation/`` and
``testing/``. A ``testing/`` folder takes its stage from the period role recorded in the run,
not from its name: runs written before the stage split scored the Q1 window under
``development_validation`` in that folder, so that window is plotted as validation.

Run as ``python -m evaluation.reporting.stage_equity_figure <run_root> --out <png>``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be selected first)
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from evaluation.reporting.stage_summary import arm_and_seed, arm_display_name  # noqa: E402

STAGES: tuple[str, ...] = ("training", "validation", "testing")
PANEL_LAYOUTS: tuple[str, ...] = ("stage", "arm", "single")
BAND_MODES: tuple[str, ...] = ("range", "std", "none")

_ARM_ORDER = (
    "price_only_m1",
    "setup_m1",
    "setup_mtf_masked_history",
    "setup_mtf_completed_history",
)
_ROLE_TO_STAGE = {"development_validation": "validation", "final_report_only": "testing"}
_STAGE_COLOURS = {"training": "#4c72b0", "validation": "#dd8452", "testing": "#55a868"}
_STAGE_LINESTYLES = {"training": "--", "validation": "-.", "testing": "-"}
_SUMMARY_FIELDS = (
    "arm",
    "stage",
    "n_seeds",
    "start",
    "end",
    "final_return_pct_mean",
    "final_return_pct_std",
    "final_return_pct_min",
    "final_return_pct_max",
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageEquity:
    """One stage's equity curve for one experiment key.

    Attributes:
        key: Experiment key such as ``setup_m1__seed42``.
        arm: Arm name parsed from the key.
        seed: Seed parsed from the key.
        stage: One of ``STAGES``.
        equity: Account equity indexed by UTC bar timestamp.
        initial_balance: Starting balance of the run, used to express equity as a return.
    """

    key: str
    arm: str
    seed: int
    stage: str
    equity: pd.Series
    initial_balance: float


def read_stage_equity(run_root: Path) -> list[StageEquity]:
    """Read every stage's equity curve under one experiment run root.

    Args:
        run_root: Experiment run output directory containing ``runs/attempts``.

    Returns:
        One record per key and stage, ordered by key then stage. Stages with no equity file
        are absent, so the caller sees them as missing rather than empty.

    Raises:
        ValueError: If one key has two attempts that each wrote stage equity.
    """
    series: list[StageEquity] = []
    run_dirs: dict[str, Path] = {}
    for run_dir in sorted((run_root / "runs" / "attempts").glob("*/attempt*/*/*")):
        if not (run_dir / "config.yaml").is_file():
            continue
        folders = _stage_folders(run_dir)
        if not folders:
            # An attempt that stopped before writing any stage equity; a retry holds the result.
            continue
        key = run_dir.parent.name
        if key in run_dirs:
            raise ValueError(
                f"experiment key {key} has two attempts with stage equity: {run_dirs[key]} and {run_dir}"
            )
        run_dirs[key] = run_dir
        arm, seed = arm_and_seed(key)
        initial_balance = _initial_balance(run_dir)
        for stage, folder in folders.items():
            equity = _load_equity(run_dir / folder / "equity.csv")
            series.append(StageEquity(key, arm, seed, stage, equity, initial_balance))
    return series


def plot_stage_equity(
    series: Sequence[StageEquity],
    output: Path,
    *,
    stages: Sequence[str] = STAGES,
    panels: str = "stage",
    band: str = "range",
    show_seeds: bool = False,
    colour_seeds: bool = False,
    title: str | None = None,
) -> Path:
    """Draw the mean return curve of each arm and stage, with a band across seeds.

    Args:
        series: Stage equity records, typically from ``read_stage_equity``.
        output: PNG path to write; its parent directory is created when missing.
        stages: Stages to show. Leaving one out hides it everywhere.
        panels: ``"stage"`` for one subplot per stage, ``"arm"`` for one per arm, or
            ``"single"`` for one axes holding every arm and stage.
        band: ``"range"`` for the min-max across seeds, ``"std"`` for the mean plus or minus
            one standard deviation, or ``"none"``.
        show_seeds: Also draw each seed's curve as a thin line.
        colour_seeds: Colour each seed's line by seed, the same in every panel, draw the mean in
            black, and show one shared legend. Needs ``show_seeds``.
        title: Figure title; ``None`` draws a default, an empty string draws none.

    Returns:
        The PNG path that was written.

    Raises:
        ValueError: If an option is unknown, ``colour_seeds`` lacks ``show_seeds``, or no series
            remain for the enabled stages.
    """
    _check_options(stages, panels, band)
    if colour_seeds and not show_seeds:
        raise ValueError("colour_seeds needs show_seeds")
    selected = [record for record in series if record.stage in stages]
    seed_colours = (
        _seed_colours(sorted({record.seed for record in selected})) if colour_seeds else None
    )
    arms = sorted({record.arm for record in selected}, key=_arm_sort_key)
    if not arms:
        raise ValueError(f"no equity series for the enabled stages {list(stages)}")
    colours = _arm_colours(arms)

    if panels == "stage":
        fig, axes = _grid(len(stages))
        for ax, stage in zip(axes, stages, strict=True):
            for arm in arms:
                records = _select(selected, arm=arm, stage=stage)
                if records:
                    _draw_group(
                        ax,
                        records,
                        colour=colours[arm],
                        label=arm_display_name(arm),
                        band=band,
                        show_seeds=show_seeds,
                        seed_colours=seed_colours,
                    )
            ax.set_title(stage.capitalize())
    elif panels == "arm":
        fig, axes = _grid(len(arms))
        for ax, arm in zip(axes, arms, strict=True):
            for stage in stages:
                records = _select(selected, arm=arm, stage=stage)
                if records:
                    _draw_group(
                        ax,
                        records,
                        colour=_STAGE_COLOURS[stage],
                        label="Mean over seeds" if len(stages) == 1 else stage.capitalize(),
                        band=band,
                        show_seeds=show_seeds,
                        seed_colours=seed_colours,
                    )
            ax.set_title(arm_display_name(arm))
    else:
        fig, axes = _grid(1)
        ax = axes[0]
        for arm in arms:
            for stage in stages:
                records = _select(selected, arm=arm, stage=stage)
                if records:
                    _draw_group(
                        ax,
                        records,
                        colour=colours[arm],
                        label=f"{arm_display_name(arm)}, {stage}",
                        band=band,
                        show_seeds=show_seeds,
                        seed_colours=seed_colours,
                        linestyle=_STAGE_LINESTYLES[stage],
                    )
        ax.set_title("All models and stages")

    shared_legend = seed_colours is not None
    for ax in axes:
        if ax.lines:
            if not shared_legend:
                ax.legend(fontsize=8, loc="best")
        else:
            ax.text(0.5, 0.5, "no equity for this panel", ha="center", transform=ax.transAxes)
        ax.set_ylabel("Return (%)")
        ax.grid(alpha=0.3)
    if title != "":
        fig.suptitle(title or "Equity return by stage: mean over seeds")
    for ax in axes:
        low, high = ax.get_xlim()
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if high - low < 250 else 2))  # type: ignore[no-untyped-call]
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))  # type: ignore[no-untyped-call]
        ax.tick_params(axis="x", labelsize=8)
    if shared_legend:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            fontsize=9,
            frameon=False,
            borderaxespad=0.1,
        )
        # Reserve only the legend's own strip so no gap is left between it and the panels.
        fig.tight_layout(rect=(0, 0.25 / fig.get_figheight(), 1, 1))
    else:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return output


def stage_summary_rows(
    series: Sequence[StageEquity], *, arms: Sequence[str], stages: Sequence[str]
) -> list[dict[str, Any]]:
    """Return one row per arm and stage with the mean and spread of final returns across seeds.

    Args:
        series: Stage equity records to summarise.
        arms: Arms to include, in output order.
        stages: Stages to include, in output order.

    Returns:
        One row per arm and stage. A combination with no seeds has ``n_seeds`` 0 and empty
        statistics, so a missing stage is visible rather than dropped.
    """
    rows: list[dict[str, Any]] = []
    for arm in arms:
        for stage in stages:
            records = _select(series, arm=arm, stage=stage)
            if not records:
                rows.append(_summary_row(arm, stage, n_seeds=0))
                continue
            matrix = _return_matrix(records)
            final = matrix.iloc[-1].dropna()
            rows.append(
                _summary_row(
                    arm,
                    stage,
                    n_seeds=int(final.size),
                    start=str(matrix.index[0]),
                    end=str(matrix.index[-1]),
                    mean=float(final.mean()),
                    std=float(final.std(ddof=1)) if final.size > 1 else None,
                    low=float(final.min()),
                    high=float(final.max()),
                )
            )
    return rows


def write_stage_equity_report(
    run_root: Path,
    output: Path,
    *,
    stages: Sequence[str] = STAGES,
    arms: Sequence[str] | None = None,
    panels: str = "stage",
    band: str = "range",
    show_seeds: bool = False,
    colour_seeds: bool = False,
    title: str | None = None,
) -> tuple[Path, Path]:
    """Read one run root, write the stage figure, and write its summary CSV beside it.

    Args:
        run_root: Experiment run output directory containing ``runs/attempts``.
        output: PNG path; the summary is written next to it as ``<stem>_summary.csv``.
        stages: Stages to include. Any stage left out is excluded from the figure and summary.
        arms: Optional arm names to keep; ``None`` keeps every arm found.
        panels: Subplot layout, as in ``plot_stage_equity``.
        band: Seed band, as in ``plot_stage_equity``.
        show_seeds: Also draw each seed as a thin line.
        colour_seeds: Colour each seed line by seed with one shared legend, as in
            ``plot_stage_equity``.
        title: Optional figure title.

    Returns:
        The PNG path and the summary CSV path.

    Raises:
        ValueError: If an option is unknown, the arm filter matches nothing, or no equity is
            found for the enabled stages.
    """
    _check_options(stages, panels, band)
    series = read_stage_equity(run_root)
    if arms is not None:
        series = [record for record in series if record.arm in arms]
        if not series:
            raise ValueError(f"no equity series for arms {list(arms)} under {run_root}")
    enabled = [stage for stage in STAGES if stage in stages]
    selected = [record for record in series if record.stage in enabled]
    all_arms = sorted({record.arm for record in series})
    rows = stage_summary_rows(series, arms=all_arms, stages=enabled)
    for row in rows:
        if row["n_seeds"] == 0:
            log.warning(
                "no equity for arm %s stage %s under %s", row["arm"], row["stage"], run_root
            )
    png = plot_stage_equity(
        selected,
        output,
        stages=enabled,
        panels=panels,
        band=band,
        show_seeds=show_seeds,
        colour_seeds=colour_seeds,
        title=title,
    )
    summary = output.with_name(f"{output.stem}_summary.csv")
    _write_summary(summary, rows)
    return png, summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the stage equity report from the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_root", type=Path, help="experiment run output directory")
    parser.add_argument("--out", type=Path, required=True, help="PNG path to write")
    parser.add_argument("--training", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--testing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arm", action="append", help="keep this arm; repeat for several")
    parser.add_argument("--panels", choices=PANEL_LAYOUTS, default="stage")
    parser.add_argument("--band", choices=BAND_MODES, default="range")
    parser.add_argument("--show-seeds", action="store_true")
    parser.add_argument(
        "--colour-seeds",
        action="store_true",
        help="colour each seed line by seed with one shared legend (needs --show-seeds)",
    )
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    stages = tuple(stage for stage in STAGES if getattr(args, stage))
    if not stages:
        parser.error("turn on at least one of --training, --validation, --testing")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    png, summary = write_stage_equity_report(
        args.run_root,
        args.out,
        stages=stages,
        arms=args.arm,
        panels=args.panels,
        band=args.band,
        show_seeds=args.show_seeds,
        colour_seeds=args.colour_seeds,
        title=args.title,
    )
    print(png)
    print(summary)
    return 0


def _check_options(stages: Sequence[str], panels: str, band: str) -> None:
    """Raise ``ValueError`` for an unknown stage, layout or band mode.

    Args:
        stages: Stage names to check against ``STAGES``.
        panels: Layout name to check against ``PANEL_LAYOUTS``.
        band: Band mode to check against ``BAND_MODES``.

    Raises:
        ValueError: If a stage, layout or band mode is unknown.
    """
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage {unknown}; expected a subset of {list(STAGES)}")
    if panels not in PANEL_LAYOUTS:
        raise ValueError(f"panels must be one of {list(PANEL_LAYOUTS)}, got {panels!r}")
    if band not in BAND_MODES:
        raise ValueError(f"band must be one of {list(BAND_MODES)}, got {band!r}")


def _stage_folders(run_dir: Path) -> dict[str, str]:
    """Map each stage with an equity file in one run directory to the folder that holds it.

    ``training`` and ``validation`` folders name their own stage. A ``testing`` folder takes
    the stage of the role recorded in the run, so a legacy run's Q1 window is validation.

    Args:
        run_dir: Run directory that holds the stage folders.

    Returns:
        Stage name to the folder name that holds its ``equity.csv``.

    Raises:
        ValueError: If two folders of one run name the same stage.
    """
    folders: dict[str, str] = {}
    if (run_dir / "training" / "equity.csv").is_file():
        folders["training"] = "training"
    if (run_dir / "validation" / "equity.csv").is_file():
        folders["validation"] = "validation"
    if (run_dir / "testing" / "equity.csv").is_file():
        stage = _testing_folder_stage(run_dir)
        if stage is None:
            log.warning(
                "skipping %s: no period role recorded to name its stage", run_dir / "testing"
            )
        elif stage in folders:
            raise ValueError(f"{run_dir} has two folders for the {stage} stage")
        else:
            folders[stage] = "testing"
    return folders


def _testing_folder_stage(run_dir: Path) -> str | None:
    """Return the stage a ``testing`` folder holds, from the roles recorded in the run.

    Args:
        run_dir: Run directory whose evaluation records name the period roles.

    Returns:
        ``"testing"`` for a final-report role, ``"validation"`` for a development-validation
        role, or ``None`` when no role is recorded.
    """
    stages_path = run_dir / "evaluations" / "stages.json"
    report_path = run_dir / "evaluations" / "test_report_only.json"
    if stages_path.is_file():
        payload = json.loads(stages_path.read_text(encoding="utf-8"))
        roles = {str(record["role"]) for record in payload["stages"]}
    elif report_path.is_file():
        roles = {str(json.loads(report_path.read_text(encoding="utf-8"))["role"])}
    else:
        roles = set()
    if "final_report_only" in roles:
        return "testing"
    if "development_validation" in roles:
        return "validation"
    return None


def _initial_balance(run_dir: Path) -> float:
    """Return the account starting balance recorded in the run's config snapshot.

    Args:
        run_dir: Run directory holding ``config.yaml``.

    Returns:
        The initial account balance.
    """
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return float(config["account"]["initial_balance"])


def _load_equity(path: Path) -> pd.Series:
    """Load an ``equity.csv`` file as a float series indexed by UTC timestamps.

    Args:
        path: Path to the ``equity.csv`` file.

    Returns:
        Equity values sorted by time, with the last value kept for a repeated timestamp.
    """
    frame = pd.read_csv(path, index_col=0)
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True, format="ISO8601"))
    values = frame.iloc[:, 0].to_numpy(dtype=float)
    series = pd.Series(values, index=index, name="equity").sort_index()
    # A bar timestamp can repeat; its last recorded value is the state at the end of that bar.
    return series[~series.index.duplicated(keep="last")]


def _select(series: Sequence[StageEquity], *, arm: str, stage: str) -> list[StageEquity]:
    """Return the records of one arm and stage.

    Args:
        series: Stage equity records to filter.
        arm: Arm name to keep.
        stage: Stage name to keep.

    Returns:
        The matching records, in input order.
    """
    return [record for record in series if record.arm == arm and record.stage == stage]


def _return_matrix(records: Sequence[StageEquity]) -> pd.DataFrame:
    """Return each seed's percent return on one shared time index, held forward between bars.

    Args:
        records: Records of one arm and stage, one per seed.

    Returns:
        A frame with one column per seed and one row per timestamp.
    """
    columns = {
        record.seed: (record.equity / record.initial_balance - 1.0) * 100.0 for record in records
    }
    return pd.DataFrame(columns).sort_index().ffill()


def _band(matrix: pd.DataFrame, band: str) -> tuple[pd.Series, pd.Series | None, pd.Series | None]:
    """Return the mean across seeds and the lower and upper band for one band mode.

    Args:
        matrix: Seed returns with one column per seed.
        band: ``"range"``, ``"std"`` or ``"none"``.

    Returns:
        The mean, and the lower and upper band; the band is ``None`` for ``"none"``.
    """
    mean = matrix.mean(axis=1)
    if band == "range":
        return mean, matrix.min(axis=1), matrix.max(axis=1)
    if band == "std":
        spread = matrix.std(axis=1, ddof=1)
        return mean, mean - spread, mean + spread
    return mean, None, None


def _draw_group(
    ax: Any,
    records: Sequence[StageEquity],
    *,
    colour: Any,
    label: str,
    band: str,
    show_seeds: bool,
    seed_colours: Mapping[int, Any] | None = None,
    linestyle: str = "-",
) -> None:
    """Draw the seed mean, its band and optionally each seed for one arm and stage.

    Args:
        ax: Axes to draw on.
        records: Records of one arm and stage, one per seed.
        colour: Line and band colour.
        label: Legend label; the seed count is appended.
        band: Band mode, as in ``_band``.
        show_seeds: Also draw each seed as a thin line.
        seed_colours: Colour per seed. When given, seed lines use them and the mean is black.
        linestyle: Matplotlib line style of the mean line.
    """
    matrix = _return_matrix(records)
    mean, low, high = _band(matrix, band)
    if show_seeds:
        # Without a band the seed lines carry the spread, so they are drawn stronger.
        seed_alpha, seed_width = (0.5, 0.9) if band == "none" else (0.25, 0.7)
        for seed in matrix.columns:
            ax.plot(
                matrix.index,
                matrix[seed],
                color=seed_colours[int(seed)] if seed_colours is not None else colour,
                alpha=0.8 if seed_colours is not None else seed_alpha,
                linewidth=seed_width,
                label=f"Seed {seed}" if seed_colours is not None else None,
            )
    if low is not None and high is not None:
        ax.fill_between(matrix.index, low, high, color=colour, alpha=0.18, linewidth=0)
    ax.plot(
        matrix.index,
        mean,
        color="black" if seed_colours is not None else colour,
        linestyle=linestyle,
        linewidth=2.2 if seed_colours is not None else 1.8,
        label=f"{label} (n={len(records)})",
    )


def _seed_colours(seeds: Sequence[int]) -> dict[int, Any]:
    """Assign each seed a fixed colour from the tab10 cycle, in sorted seed order.

    Args:
        seeds: Seed values in the order to colour them.

    Returns:
        Seed to an RGBA colour, the same in every panel.
    """
    cmap = matplotlib.colormaps["tab10"]
    return {seed: cmap(index % 10) for index, seed in enumerate(seeds)}


def _arm_sort_key(arm: str) -> tuple[int, str]:
    """Order known arms as the study lists them, then any other arm by name.

    Args:
        arm: Arm name.

    Returns:
        Sort key placing the study arms first.
    """
    return (_ARM_ORDER.index(arm) if arm in _ARM_ORDER else len(_ARM_ORDER), arm)


def _arm_colours(arms: Sequence[str]) -> dict[str, Any]:
    """Assign each arm a stable colour from the tab10 cycle, in sorted arm order.

    Args:
        arms: Arm names in the order to colour them.

    Returns:
        Arm name to an RGBA colour.
    """
    cmap = matplotlib.colormaps["tab10"]
    return {arm: cmap(index % 10) for index, arm in enumerate(arms)}


def _grid(count: int) -> tuple[Any, Any]:
    """Return a figure and a flat array of ``count`` visible axes in a grid of at most three columns (two for four).

    Args:
        count: Number of axes to create.

    Returns:
        The figure and its first ``count`` axes, in reading order.
    """
    ncols = 2 if count == 4 else min(count, 3)
    nrows = -(-count // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.5 * ncols, 4.2 * nrows),
        squeeze=False,
        sharey=True,
    )
    flat = axes.ravel()
    for unused in flat[count:]:
        unused.set_visible(False)
    return fig, flat[:count]


def _summary_row(
    arm: str,
    stage: str,
    *,
    n_seeds: int,
    start: str | None = None,
    end: str | None = None,
    mean: float | None = None,
    std: float | None = None,
    low: float | None = None,
    high: float | None = None,
) -> dict[str, Any]:
    """Build one summary row with the field names of ``_SUMMARY_FIELDS``.

    Args:
        arm: Arm name.
        stage: Stage name.
        n_seeds: Number of seeds that contributed.
        start: First timestamp of the stage, or ``None``.
        end: Last timestamp of the stage, or ``None``.
        mean: Mean final return in percent, or ``None``.
        std: Sample standard deviation of the final return, or ``None``.
        low: Minimum final return in percent, or ``None``.
        high: Maximum final return in percent, or ``None``.

    Returns:
        One row keyed by ``_SUMMARY_FIELDS``.
    """
    return {
        "arm": arm,
        "stage": stage,
        "n_seeds": n_seeds,
        "start": start,
        "end": end,
        "final_return_pct_mean": mean,
        "final_return_pct_std": std,
        "final_return_pct_min": low,
        "final_return_pct_max": high,
    }


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the summary rows as CSV with a fixed column order.

    Args:
        path: CSV path to write; its parent directory is created when missing.
        rows: Rows keyed by ``_SUMMARY_FIELDS``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
