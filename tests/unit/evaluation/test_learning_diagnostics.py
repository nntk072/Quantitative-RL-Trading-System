"""Tests for the final-window averages and per-arm aggregation of training diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evaluation.reporting.learning_diagnostics import (
    _checkpoint_steps,
    _read_rows,
    arm_diagnostics,
    final_window_means,
    main,
    read_run_tables,
    reward_curves,
    write_run_diagnostics,
)


def test_final_window_averages_only_the_last_steps_and_skips_empty_cells() -> None:
    rows: list[dict[str, Any]] = [
        {"timestep": 0.0, "approx_kl": 9.0},
        {"timestep": 100.0, "approx_kl": 0.2},
        {"timestep": 200.0, "approx_kl": 0.4},
        {"timestep": 300.0, "approx_kl": None},
    ]
    means = final_window_means(rows, {"approx_kl": "approx_kl"}, final_steps=150)

    # The window is timestep > 300 - 150 = 150, so rows at 200 and 300 are kept; 300 is empty.
    assert means["approx_kl"] == pytest.approx(0.4)


def test_missing_column_or_no_rows_yields_none() -> None:
    assert final_window_means([], {"x": "x"}, final_steps=10) == {"x": None}
    rows: list[dict[str, Any]] = [{"timestep": 5.0, "other": 1.0}]
    assert final_window_means(rows, {"x": "x"}, final_steps=10) == {"x": None}


def test_arm_diagnostics_averages_seeds_and_keeps_the_seed_count() -> None:
    tables: dict[str, dict[str, Any]] = {
        "setup_m1__seed42": {
            "learning": [{"timestep": 10.0, "trade_setup/no_trade_rate": 0.9}],
            "training": [{"timestep": 10.0, "train/approx_kl": 0.01}],
        },
        "setup_m1__seed43": {
            "learning": [{"timestep": 10.0, "trade_setup/no_trade_rate": 1.0}],
            "training": [{"timestep": 10.0, "train/approx_kl": 0.03}],
        },
        "price_only_m1__seed42": {
            "learning": [{"timestep": 10.0, "trade_setup/no_trade_rate": None}],
            "training": [{"timestep": 10.0, "train/approx_kl": 0.02}],
        },
    }
    rows = arm_diagnostics(tables, final_steps=100)

    assert [row["arm"] for row in rows] == ["price_only_m1", "setup_m1"]
    setup = rows[1]
    assert setup["seeds"] == 2
    assert setup["no_trade"] == pytest.approx(0.95)
    assert setup["approx_kl"] == pytest.approx(0.02)
    assert rows[0]["no_trade"] is None


_LEARNING_HEADER = (
    "timestep,rollout/reward_mean,trade_setup/no_trade_rate,trade_setup/entropy_mean_nats,"
    "constraints/mean_max_loss_ratio,constraints/mean_daily_ratio,constraints/mean_max_loss_breach,"
    "action/stop_mean,action/target_mean,action/risk_mean\n"
)
_TRAINING_HEADER = (
    "timestep,train/approx_kl,train/clip_fraction,train/explained_variance,train/value_loss\n"
)


def _write_run(run_root: Path, key: str, steps: tuple[int, ...]) -> None:
    """Write one key's per-update tables and two checkpoints under the run-root layout."""
    model_dir = (
        run_root / "runs" / "attempts" / key / "attempt1" / key / "20261218_000000" / "model"
    )
    model_dir.mkdir(parents=True)
    learning = [_LEARNING_HEADER]
    training = [_TRAINING_HEADER]
    for step in steps:
        learning.append(f"{step},0.5,0.9,0.1,0.2,0.3,0,0.1,0.2,0.3,\n")
        training.append(f"{step},0.01,0.05,0.4,2.0\n")
    (model_dir / "learning_diagnostics.csv").write_text("".join(learning), encoding="utf-8")
    (model_dir / "training_log.csv").write_text("".join(training), encoding="utf-8")
    for step in (100, 200):
        (model_dir / f"ppo_ckpt_{step}_steps.zip").write_bytes(b"")
    (model_dir / "ppo_ckpt_final_steps.zip").write_bytes(b"")


def test_read_run_tables_keys_each_model_directory_and_reads_checkpoint_steps(
    tmp_path: Path,
) -> None:
    _write_run(tmp_path, "setup_m1__seed42", (100, 200))
    _write_run(tmp_path / "other", "price_only_m1__seed43", (100,))
    tables = read_run_tables(tmp_path)

    assert set(tables) == {"setup_m1__seed42"}
    table = tables["setup_m1__seed42"]
    assert [row["timestep"] for row in table["learning"]] == [100.0, 200.0]
    assert table["learning"][0]["rollout/reward_mean"] == 0.5
    assert table["learning"][0]["action/risk_mean"] == 0.3
    assert table["learning"][0]["constraints/mean_max_loss_breach"] == 0.0
    assert table["training"][0]["train/value_loss"] == 2.0
    assert table["checkpoints"] == [100, 200]


def test_reward_curves_group_points_by_arm_and_skip_missing_rewards(tmp_path: Path) -> None:
    tables: dict[str, dict[str, Any]] = {
        "setup_m1__seed42": {
            "learning": [
                {"timestep": 1.0, "rollout/reward_mean": 0.2},
                {"timestep": 2.0, "rollout/reward_mean": None},
            ],
        },
        "setup_m1__seed43": {"learning": [{"timestep": 1.0, "rollout/reward_mean": 0.4}]},
    }
    curves = reward_curves(tables)

    assert set(curves) == {"setup_m1"}
    assert curves["setup_m1"]["setup_m1__seed42"] == [(1.0, 0.2)]
    assert curves["setup_m1"]["setup_m1__seed43"] == [(1.0, 0.4)]


def test_write_run_diagnostics_writes_table_and_three_figures(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    _write_run(run_root, "setup_m1__seed42", (100, 200))
    _write_run(run_root, "price_only_m1__seed42", (100, 200))
    out_dir = tmp_path / "out"

    written = write_run_diagnostics(run_root, out_dir, final_steps=150)

    names = [path.name for path in written]
    assert names == [
        "learning_diagnostics_final_150.csv",
        "rl_learning_curves.png",
        "rl_optimisation_health.png",
        "rl_constraint_use.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in written)
    table = (
        (out_dir / "learning_diagnostics_final_150.csv").read_text(encoding="utf-8").splitlines()
    )
    assert table[0].startswith("arm,seeds,final_steps")
    assert len(table) == 3


def test_write_run_diagnostics_without_runs_writes_an_empty_table(tmp_path: Path) -> None:
    written = write_run_diagnostics(tmp_path / "missing", tmp_path / "out", final_steps=10)

    assert written[0].read_text(encoding="utf-8") == ""


def test_read_rows_turns_empty_cells_into_none(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("a,b\n1,\n2.5,3\n", encoding="utf-8")

    assert _read_rows(path) == [{"a": 1.0, "b": None}, {"a": 2.5, "b": 3.0}]


def test_checkpoint_steps_ignores_the_final_checkpoint(tmp_path: Path) -> None:
    for name in (
        "ppo_ckpt_300_steps.zip",
        "ppo_ckpt_100_steps.zip",
        "ppo_ckpt_final_steps.zip",
        "notes.txt",
    ):
        (tmp_path / name).write_bytes(b"")

    assert _checkpoint_steps(tmp_path) == [100, 300]


def test_main_writes_outputs_and_prints_each_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_root = tmp_path / "run"
    _write_run(run_root, "setup_m1__seed42", (100, 200))
    out_dir = tmp_path / "out"

    status = main([str(run_root), str(out_dir), "--final-steps", "150"])

    printed = capsys.readouterr().out.splitlines()
    assert status == 0
    assert len(printed) == 4
    assert printed[0].endswith("learning_diagnostics_final_150.csv")
