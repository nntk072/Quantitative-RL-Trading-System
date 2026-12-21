"""Summarise per-stage outcomes of an experiment run across arms and seeds.

Each key of an experiment run writes ``evaluations/stages.json`` with one record per configured
stage. This module turns those records into one row per arm and stage, so the validation and
testing outcomes of every learned model are reported from the same artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median, stdev
from typing import Any

ARM_DISPLAY_NAMES: dict[str, str] = {
    "price_only_m1": "P · Price only",
    "setup_m1": "A · Single stream",
    "setup_mtf_masked_history": "B · Cross-timeframe, masked",
    "setup_mtf_completed_history": "C · Cross-timeframe, complete",
}


def arm_display_name(arm: str) -> str:
    """Return the name a figure shows for an arm, never the configuration identifier.

    Args:
        arm: Arm (variant) name such as ``setup_m1``.

    Returns:
        The report model name for a study arm; any other arm is sentence-cased with spaces.
    """
    if arm in ARM_DISPLAY_NAMES:
        return ARM_DISPLAY_NAMES[arm]
    text = arm.replace("_", " ")
    return text[:1].upper() + text[1:]


def arm_and_seed(key: str) -> tuple[str, int]:
    """Split an experiment key such as ``setup_m1__seed42`` into its arm and seed.

    Args:
        key: Experiment key written as ``<variant>__seed<integer>``.

    Returns:
        The variant name and the integer seed.

    Raises:
        ValueError: If the key does not end in ``__seed<integer>``.
    """
    variant, separator, seed_text = key.rpartition("__seed")
    if not separator or not variant or not seed_text.isdigit():
        raise ValueError(f"experiment key must end in __seed<integer>: {key!r}")
    return variant, int(seed_text)


def stage_outcome_rows(
    stages_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Flatten each key's stage records into one row per key and stage.

    Args:
        stages_by_key: Parsed ``stages.json`` records for each experiment key.

    Returns:
        One row per key and stage with the arm, seed, stage name and its metrics. A stage
        record without ``profit_factor`` (written before that field existed) yields ``None``.
    """
    rows: list[dict[str, Any]] = []
    for key, records in sorted(stages_by_key.items()):
        arm, seed = arm_and_seed(key)
        for record in records:
            rows.append(
                {
                    "key": key,
                    "arm": arm,
                    "seed": seed,
                    "stage": str(record["name"]),
                    "role": str(record["role"]),
                    "total_return_pct": float(record["total_return_pct"]),
                    "n_trades": int(record["n_trades"]),
                    "max_drawdown_pct": 100.0 * float(record["max_drawdown"]),
                    "profit_factor": _optional_float(record.get("profit_factor")),
                }
            )
    return rows


def summarise_stage(rows: Sequence[Mapping[str, Any]], stage: str) -> list[dict[str, Any]]:
    """Summarise one stage across seeds for every arm.

    Args:
        rows: Rows from :func:`stage_outcome_rows`.
        stage: Stage name to summarise, such as ``validation`` or ``testing``.

    Returns:
        One row per arm, sorted by arm name. The standard deviation is the sample standard
        deviation over seeds and is ``None`` for a single seed. Profit factor is summarised
        over the finite values only, and the number of undefined or missing values is reported.
    """
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["stage"] == stage:
            by_arm.setdefault(str(row["arm"]), []).append(row)
    summaries: list[dict[str, Any]] = []
    for arm in sorted(by_arm):
        arm_rows = sorted(by_arm[arm], key=lambda row: int(row["seed"]))
        returns = [float(row["total_return_pct"]) for row in arm_rows]
        trades = [int(row["n_trades"]) for row in arm_rows]
        drawdowns = [float(row["max_drawdown_pct"]) for row in arm_rows]
        finite_pf = [
            float(row["profit_factor"])
            for row in arm_rows
            if row["profit_factor"] is not None and math.isfinite(float(row["profit_factor"]))
        ]
        summaries.append(
            {
                "arm": arm,
                "stage": stage,
                "seeds": len(arm_rows),
                "mean_return_pct": _mean(returns),
                "sd_return_pct": stdev(returns) if len(returns) > 1 else None,
                "min_return_pct": min(returns),
                "max_return_pct": max(returns),
                "positive_seeds": sum(1 for value in returns if value > 0.0),
                "trades_mean": _mean([float(value) for value in trades]),
                "trades_min": min(trades),
                "trades_max": max(trades),
                "max_drawdown_mean_pct": _mean(drawdowns),
                "profit_factor_median": median(finite_pf) if finite_pf else None,
                "profit_factor_finite_seeds": len(finite_pf),
                "profit_factor_missing_or_undefined_seeds": len(arm_rows) - len(finite_pf),
            }
        )
    return summaries


PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("setup_mtf_completed_history", "setup_mtf_masked_history"),
    ("setup_mtf_masked_history", "setup_m1"),
    ("setup_mtf_completed_history", "setup_m1"),
    ("setup_m1", "price_only_m1"),
)


def paired_seed_contrasts(
    rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]] = PAIRED_CONTRASTS,
    *,
    bootstrap_samples: int = 20000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return the seed-paired return difference of each arm pair on each stage.

    The units of replication are the training seeds that both arms share. Each row reports the
    mean difference of the first arm minus the second, its standard error, a percentile
    bootstrap 95% interval over the seed differences and the exact two-sided sign-flip p-value,
    which enumerates all ``2**n`` sign assignments.

    Args:
        rows: Per-key stage rows from :func:`stage_outcome_rows`.
        pairs: ``(first_arm, second_arm)`` pairs whose difference is ``first - second``.
        bootstrap_samples: Number of seed resamples for the interval.
        seed: Seed of the resampling generator.

    Returns:
        One row per stage and pair with at least two shared seeds, in stage and pair order.
    """
    out: list[dict[str, Any]] = []
    for stage in sorted({str(row["stage"]) for row in rows}):
        by_arm: dict[str, dict[int, float]] = {}
        for row in rows:
            if row["stage"] == stage:
                by_arm.setdefault(str(row["arm"]), {})[int(row["seed"])] = float(
                    row["total_return_pct"]
                )
        for first, second in pairs:
            shared = sorted(set(by_arm.get(first, {})) & set(by_arm.get(second, {})))
            if len(shared) < 2:
                continue
            diffs = [by_arm[first][s] - by_arm[second][s] for s in shared]
            n = len(diffs)
            mean = _mean(diffs)
            rng = random.Random(seed)
            means = sorted(_mean(rng.choices(diffs, k=n)) for _ in range(bootstrap_samples))
            flips = [
                abs(_mean([d * sign for d, sign in zip(diffs, signs, strict=True)]))
                for signs in itertools.product((1, -1), repeat=n)
            ]
            out.append(
                {
                    "stage": stage,
                    "first_arm": first,
                    "second_arm": second,
                    "seeds": n,
                    "mean_difference_pct": mean,
                    "standard_error_pct": stdev(diffs) / math.sqrt(n),
                    "bootstrap_low_pct": means[int(0.025 * bootstrap_samples)],
                    "bootstrap_high_pct": means[int(0.975 * bootstrap_samples) - 1],
                    "first_above_second": sum(d > 0 for d in diffs),
                    "sign_flip_p": sum(f >= abs(mean) - 1e-12 for f in flips) / len(flips),
                }
            )
    return out


def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence.

    Args:
        values: Non-empty sequence of numbers.

    Returns:
        The arithmetic mean.
    """
    return sum(values) / len(values)


def _optional_float(value: Any) -> float | None:
    """Return the value as a float, or ``None`` when it is absent.

    Args:
        value: Raw value from a stage record, or ``None``.

    Returns:
        The value as a float, or ``None``.
    """
    if value is None:
        return None
    return float(value)


def read_stage_records(*run_roots: Path) -> dict[str, list[dict[str, Any]]]:
    """Read every key's ``evaluations/stages.json`` under one or more experiment run roots.

    Args:
        *run_roots: Experiment run output directories containing ``runs/attempts``. Several roots
            merge the keys of a study that was completed by follow-up runs.

    Returns:
        Stage records keyed by experiment key. Keys without a stages artifact are absent.

    Raises:
        ValueError: If one key has a stages artifact in more than one root.
    """
    records: dict[str, list[dict[str, Any]]] = {}
    for run_root in run_roots:
        for path in sorted(
            (run_root / "runs" / "attempts").glob("*/attempt1/*/*/evaluations/stages.json")
        ):
            key = path.parts[-6]
            if key in records:
                raise ValueError(f"key {key!r} has stage records in more than one run root")
            payload = json.loads(path.read_text(encoding="utf-8"))
            records[key] = list(payload["stages"])
    return records


def best_seed_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Name the highest-return seed of every arm and stage.

    The best seed is a descriptive label of the reported outcome. It never selects a model, and
    ties go to the lowest seed.

    Args:
        rows: Rows from :func:`stage_outcome_rows`.

    Returns:
        One row per arm and stage with the best seed, its return, trades and drawdown.
    """
    best: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in sorted(rows, key=lambda item: int(item["seed"])):
        group = (str(row["arm"]), str(row["stage"]))
        if group not in best or float(row["total_return_pct"]) > float(
            best[group]["total_return_pct"]
        ):
            best[group] = row
    return [
        {
            "arm": arm,
            "stage": stage,
            "best_seed": int(row["seed"]),
            "total_return_pct": float(row["total_return_pct"]),
            "n_trades": int(row["n_trades"]),
            "max_drawdown_pct": float(row["max_drawdown_pct"]),
        }
        for (arm, stage), row in sorted(best.items())
    ]


def final_checkpoint_rows(*run_roots: Path) -> list[dict[str, Any]]:
    """Record the identity of every key's final checkpoint under one or more run roots.

    Args:
        *run_roots: Experiment run output directories containing ``runs/attempts``.

    Returns:
        One row per key with its run folder name, the checkpoint path relative to that run root,
        its size and its SHA-256 digest. Keys without ``model/ppo_final.zip`` are absent, so an
        incomplete run shows as missing rows rather than as a guessed identity.
    """
    rows: list[dict[str, Any]] = []
    pattern = "runs/attempts/*/attempt1/*/*/model/ppo_final.zip"
    for run_root in run_roots:
        for path in sorted(run_root.glob(pattern)):
            arm, seed = arm_and_seed(path.parts[-6])
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            rows.append(
                {
                    "key": path.parts[-6],
                    "arm": arm,
                    "seed": seed,
                    "run": run_root.name,
                    "checkpoint": str(path.relative_to(run_root)),
                    "bytes": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )
    return rows


def arm_rank(arm: str) -> tuple[int, str]:
    """Order the study arms P, A, B, C first, then any other arm by name.

    Args:
        arm: Arm name.

    Returns:
        Sort key.
    """
    names = list(ARM_DISPLAY_NAMES)
    return (names.index(arm) if arm in names else len(names), arm)


def plot_seed_outcomes(rows: Sequence[Mapping[str, Any]], stage: str, path: Path) -> Path:
    """Draw each seed's return and trade count of one stage, with each arm's mean as a bar.

    Args:
        rows: Rows from :func:`stage_outcome_rows`.
        stage: Stage name to draw, such as ``validation`` or ``testing``.
        path: PNG file to write.

    Returns:
        The written path.

    Raises:
        ValueError: If no row belongs to ``stage``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stage_rows = [row for row in rows if row["stage"] == stage]
    if not stage_rows:
        raise ValueError(f"no rows for stage {stage!r}")
    arms = sorted({str(row["arm"]) for row in stage_rows}, key=arm_rank)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, field, label in (
        (axes[0], "total_return_pct", "Return (%)"),
        (axes[1], "n_trades", "Completed trades (count)"),
    ):
        means = []
        for position, arm in enumerate(arms):
            values = [float(row[field]) for row in stage_rows if row["arm"] == arm]
            mean = _mean(values)
            means.append(mean)
            axis.bar(position, mean, color="#cccccc", width=0.6, zorder=1)
            axis.scatter(
                [position + 0.12 * ((index % 3) - 1) for index in range(len(values))],
                values,
                color="#0072B2",
                s=22,
                zorder=2,
            )
        axis.set_xticks(
            range(len(arms)), [arm_display_name(arm) for arm in arms], rotation=20, ha="right"
        )
        axis.set_ylabel(label)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_stage_summary(run_root: Path | Sequence[Path], out_dir: Path) -> list[Path]:
    """Write the per-key stage rows, per-stage summaries, best seeds and checkpoint identities.

    Args:
        run_root: Experiment run output directory, or several that together hold one study.
        out_dir: Directory that receives the CSV files.

    Returns:
        The paths written, in order: the per-key rows, each stage summary, the best seeds, then
        the final-checkpoint manifest.
    """
    run_roots = [run_root] if isinstance(run_root, Path) else list(run_root)
    rows = stage_outcome_rows(read_stage_records(*run_roots))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "stage_outcomes.csv"]
    _write_csv(written[0], rows)
    for stage in sorted({str(row["stage"]) for row in rows}):
        path = out_dir / f"stage_summary_{stage}.csv"
        _write_csv(path, summarise_stage(rows, stage))
        written.append(path)
    for stage in sorted({str(row["stage"]) for row in rows}):
        written.append(plot_seed_outcomes(rows, stage, out_dir / f"seed_outcomes_{stage}.png"))
    extras = (
        ("best_seed_by_arm_stage.csv", best_seed_rows(rows)),
        ("paired_contrasts.csv", paired_seed_contrasts(rows)),
        ("final_checkpoints.csv", final_checkpoint_rows(*run_roots)),
    )
    for name, extra_rows in extras:
        written.append(out_dir / name)
        _write_csv(written[-1], extra_rows)
    return written


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows of equal key sets to a CSV file with a header line.

    Args:
        path: CSV file to write; an empty row list leaves an empty file.
        rows: Mappings sharing the same keys, written in the first row's key order.
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: summarise one experiment run's stage artifacts.

    Args:
        argv: Command-line arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status, ``0`` on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_roots", type=Path, nargs="+", help="experiment run output directory or directories"
    )
    parser.add_argument("out_dir", type=Path, help="directory that receives the CSV files")
    arguments = parser.parse_args(argv)
    for path in write_stage_summary(arguments.run_roots, arguments.out_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
