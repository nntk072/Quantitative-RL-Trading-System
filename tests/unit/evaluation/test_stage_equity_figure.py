"""Stage equity figures take stage toggles, classify folders by recorded role, and average seeds."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from evaluation.reporting.stage_equity_figure import (
    main,
    plot_stage_equity,
    read_stage_equity,
    stage_summary_rows,
    write_stage_equity_report,
)

_STAMP = "20261216_000000_rl_train_seed42_tcn"


def _write_equity(path: Path, values: Sequence[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",equity"]
    lines += [f"2026-01-{day:02d}T00:00:00+00:00,{value}" for day, value in enumerate(values, 2)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_run(
    root: Path,
    key: str,
    folders: dict[str, list[float]],
    *,
    stamp: str = _STAMP,
    test_role: str | None = None,
    stage_roles: Sequence[str] | None = None,
) -> Path:
    run_dir = root / "runs" / "attempts" / key / "attempt1" / key / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("account:\n  initial_balance: 100.0\n", encoding="utf-8")
    for folder, values in folders.items():
        _write_equity(run_dir / folder / "equity.csv", values)
    evaluations = run_dir / "evaluations"
    evaluations.mkdir()
    if test_role is not None:
        report = {"role": test_role}
        (evaluations / "test_report_only.json").write_text(json.dumps(report), encoding="utf-8")
    if stage_roles is not None:
        stages = [{"name": f"stage{i}", "role": role} for i, role in enumerate(stage_roles)]
        payload = {"schema_version": 1, "seed": 42, "stages": stages}
        (evaluations / "stages.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_legacy_testing_folder_with_validation_role_is_read_as_validation(tmp_path: Path) -> None:
    _make_run(
        tmp_path,
        "setup_m1__seed42",
        {"training": [110.0, 120.0], "testing": [105.0, 108.0]},
        test_role="development_validation",
    )

    series = read_stage_equity(tmp_path)

    assert sorted(record.stage for record in series) == ["training", "validation"]
    validation = next(record for record in series if record.stage == "validation")
    assert (validation.arm, validation.seed) == ("setup_m1", 42)
    assert validation.equity.iloc[-1] == pytest.approx(108.0)


def test_new_layout_names_validation_and_testing_folders_by_their_stage(tmp_path: Path) -> None:
    _make_run(
        tmp_path,
        "setup_m1__seed43",
        {"training": [110.0], "validation": [101.0], "testing": [102.0]},
        stage_roles=["development_validation", "final_report_only"],
    )

    stages = sorted(record.stage for record in read_stage_equity(tmp_path))

    assert stages == ["testing", "training", "validation"]


def test_equity_timestamps_with_and_without_fractional_seconds_are_read(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0, 111.0]})
    (run_dir / "training" / "equity.csv").write_text(
        ",equity\n2025-01-13 17:42:00.229000+03:00,110.0\n2025-01-13 17:43:00+03:00,111.0\n",
        encoding="utf-8",
    )

    (record,) = read_stage_equity(tmp_path)

    assert record.equity.index.is_monotonic_increasing
    assert record.equity.iloc[-1] == pytest.approx(111.0)


def test_repeated_bar_timestamp_keeps_its_last_equity(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0]})
    (run_dir / "training" / "equity.csv").write_text(
        ",equity\n2025-01-13 17:42:00+03:00,110.0\n2025-01-13 17:42:00+03:00,112.5\n",
        encoding="utf-8",
    )

    (record,) = read_stage_equity(tmp_path)

    assert record.equity.index.is_unique
    assert record.equity.iloc[-1] == pytest.approx(112.5)


def test_mean_and_spread_across_seeds_of_final_return(tmp_path: Path) -> None:
    _make_run(
        tmp_path, "setup_m1__seed42", {"testing": [110.0, 110.0]}, stage_roles=["final_report_only"]
    )
    _make_run(
        tmp_path, "setup_m1__seed43", {"testing": [130.0, 130.0]}, stage_roles=["final_report_only"]
    )

    (row,) = stage_summary_rows(read_stage_equity(tmp_path), arms=["setup_m1"], stages=["testing"])

    assert row["n_seeds"] == 2
    assert row["final_return_pct_mean"] == pytest.approx(20.0)
    assert row["final_return_pct_std"] == pytest.approx(math.sqrt(200.0))
    assert row["final_return_pct_min"] == pytest.approx(10.0)
    assert row["final_return_pct_max"] == pytest.approx(30.0)


def test_toggled_off_stage_is_excluded_and_missing_stage_reports_zero_seeds(tmp_path: Path) -> None:
    _make_run(
        tmp_path,
        "setup_m1__seed42",
        {"training": [110.0], "testing": [120.0]},
        stage_roles=["final_report_only"],
    )

    png, summary = write_stage_equity_report(
        tmp_path, tmp_path / "out" / "plot.png", stages=("testing", "validation")
    )

    rows = list(csv.DictReader(summary.open(encoding="utf-8")))
    assert [(row["arm"], row["stage"], row["n_seeds"]) for row in rows] == [
        ("setup_m1", "validation", "0"),
        ("setup_m1", "testing", "1"),
    ]
    assert png.is_file()


def test_two_attempts_with_stage_equity_for_one_key_are_rejected(tmp_path: Path) -> None:
    _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0]})
    _make_run(tmp_path, "setup_m1__seed42", {"training": [111.0]}, stamp="20261217_000000_x_seed42")

    with pytest.raises(ValueError, match="two attempts with stage equity"):
        read_stage_equity(tmp_path)


def test_retry_after_an_attempt_without_stage_equity_reads_the_retry(tmp_path: Path) -> None:
    key = "setup_m1__seed42"
    failed = tmp_path / "runs" / "attempts" / key / "attempt1" / key / _STAMP
    failed.mkdir(parents=True)
    (failed / "config.yaml").write_text("account:\n  initial_balance: 100.0\n", encoding="utf-8")
    run_dir = tmp_path / "runs" / "attempts" / key / "attempt2" / key / _STAMP
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("account:\n  initial_balance: 100.0\n", encoding="utf-8")
    _write_equity(run_dir / "training" / "equity.csv", [110.0])

    (record,) = read_stage_equity(tmp_path)

    assert (record.key, record.stage) == (key, "training")
    assert record.equity.iloc[-1] == pytest.approx(110.0)


def test_two_folders_naming_one_stage_are_rejected(tmp_path: Path) -> None:
    _make_run(
        tmp_path,
        "setup_m1__seed42",
        {"validation": [101.0], "testing": [102.0]},
        test_role="development_validation",
    )

    with pytest.raises(ValueError, match="two folders for the validation stage"):
        read_stage_equity(tmp_path)


def test_unknown_layout_and_stage_are_rejected(tmp_path: Path) -> None:
    _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0]})
    series = read_stage_equity(tmp_path)

    with pytest.raises(ValueError, match="panels must be one of"):
        plot_stage_equity(series, tmp_path / "p.png", panels="grid")
    with pytest.raises(ValueError, match="unknown stage"):
        plot_stage_equity(series, tmp_path / "p.png", stages=("holdout",))


@pytest.mark.parametrize("panels", ["stage", "arm", "single"])
@pytest.mark.parametrize("band", ["range", "std", "none"])
def test_every_layout_and_band_writes_a_figure(tmp_path: Path, panels: str, band: str) -> None:
    _make_run(
        tmp_path,
        "setup_m1__seed42",
        {"training": [110.0, 120.0], "testing": [125.0]},
        stage_roles=["final_report_only"],
    )
    _make_run(
        tmp_path,
        "setup_m1__seed43",
        {"training": [105.0, 118.0], "testing": [128.0]},
        stage_roles=["final_report_only"],
    )
    _make_run(
        tmp_path,
        "price_only_m1__seed42",
        {"training": [100.0, 103.0], "testing": [99.0]},
        stage_roles=["final_report_only"],
    )

    png, summary = write_stage_equity_report(
        tmp_path,
        tmp_path / f"{panels}_{band}.png",
        panels=panels,
        band=band,
        show_seeds=True,
    )

    assert png.stat().st_size > 0
    assert summary.is_file()


def test_colour_seeds_draws_one_coloured_line_per_seed_and_a_black_mean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    for seed in (42, 43):
        _make_run(
            tmp_path,
            f"setup_m1__seed{seed}",
            {"training": [100.0 + seed, 101.0 + seed]},
        )
    series = read_stage_equity(tmp_path)
    closed: list[Any] = []

    def keep_figure(fig: Any = None) -> None:
        """Record the figure instead of closing it so its axes can be inspected."""
        closed.append(fig)

    monkeypatch.setattr(plt, "close", keep_figure)
    plot_stage_equity(
        series,
        tmp_path / "seeds.png",
        stages=("training",),
        panels="arm",
        band="none",
        show_seeds=True,
        colour_seeds=True,
    )
    ax = closed[0].axes[0]
    colours = [line.get_color() for line in ax.lines]
    labels = [line.get_label() for line in ax.lines]

    assert labels == ["Seed 42", "Seed 43", "Mean over seeds (n=2)"]
    assert colours[0] != colours[1]
    assert colours[2] == "black"
    assert ax.get_legend() is None


def test_colour_seeds_requires_show_seeds(tmp_path: Path) -> None:
    _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0]})

    with pytest.raises(ValueError, match="colour_seeds needs show_seeds"):
        plot_stage_equity(
            read_stage_equity(tmp_path), tmp_path / "p.png", colour_seeds=True, show_seeds=False
        )


def test_cli_toggles_and_arm_filter_write_figure_and_summary(tmp_path: Path) -> None:
    for key in ("setup_m1__seed42", "price_only_m1__seed42"):
        _make_run(
            tmp_path,
            key,
            {"training": [110.0], "testing": [120.0]},
            stage_roles=["final_report_only"],
        )

    code = main(
        [
            str(tmp_path),
            "--out",
            str(tmp_path / "fig" / "stage.png"),
            "--no-training",
            "--arm",
            "setup_m1",
            "--panels",
            "arm",
        ]
    )

    assert code == 0
    rows = list(csv.DictReader((tmp_path / "fig" / "stage_summary.csv").open(encoding="utf-8")))
    assert {row["arm"] for row in rows} == {"setup_m1"}
    assert {row["stage"] for row in rows} == {"validation", "testing"}


def test_cli_rejects_turning_every_stage_off(tmp_path: Path) -> None:
    _make_run(tmp_path, "setup_m1__seed42", {"training": [110.0]})

    with pytest.raises(SystemExit):
        main(
            [
                str(tmp_path),
                "--out",
                str(tmp_path / "x.png"),
                "--no-training",
                "--no-validation",
                "--no-testing",
            ]
        )
