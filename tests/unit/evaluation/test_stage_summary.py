"""Tests for the per-arm summary of stage outcomes across seeds."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from evaluation.reporting.stage_summary import (
    _write_csv,
    arm_and_seed,
    main,
    stage_outcome_rows,
    summarise_stage,
    write_stage_summary,
)


def _record(stage: str, ret: float, trades: int, dd: float, pf: float | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": stage,
        "role": "development_validation" if stage == "validation" else "final_report_only",
        "total_return_pct": ret,
        "n_trades": trades,
        "max_drawdown": dd,
    }
    if pf is not None or stage == "validation":
        record["profit_factor"] = pf
    return record


def test_arm_and_seed_splits_the_key_and_rejects_other_names() -> None:
    assert arm_and_seed("setup_mtf_completed_history__seed47") == (
        "setup_mtf_completed_history",
        47,
    )
    with pytest.raises(ValueError, match="__seed"):
        arm_and_seed("setup_m1")


def test_summary_reports_seed_statistics_and_undefined_profit_factors() -> None:
    stages = {
        "setup_m1__seed42": [_record("validation", 2.0, 10, 0.01, 1.5)],
        "setup_m1__seed43": [_record("validation", -1.0, 20, 0.03, math.inf)],
        "setup_m1__seed44": [_record("validation", 0.0, 30, 0.02, None)],
        "price_only_m1__seed42": [_record("validation", 5.0, 100, 0.05, 2.0)],
    }
    rows = summarise_stage(stage_outcome_rows(stages), "validation")

    assert [row["arm"] for row in rows] == ["price_only_m1", "setup_m1"]
    setup = rows[1]
    assert setup["seeds"] == 3
    assert setup["mean_return_pct"] == pytest.approx(1.0 / 3.0)
    assert setup["sd_return_pct"] == pytest.approx(1.5275252316519468)
    assert (setup["min_return_pct"], setup["max_return_pct"]) == (-1.0, 2.0)
    assert setup["positive_seeds"] == 1
    assert (setup["trades_min"], setup["trades_max"], setup["trades_mean"]) == (10, 30, 20.0)
    assert setup["max_drawdown_mean_pct"] == pytest.approx(2.0)
    assert setup["profit_factor_median"] == pytest.approx(1.5)
    assert setup["profit_factor_finite_seeds"] == 1
    assert setup["profit_factor_missing_or_undefined_seeds"] == 2


def test_single_seed_has_no_standard_deviation_and_missing_stage_yields_no_rows() -> None:
    rows = stage_outcome_rows({"price_only_m1__seed42": [_record("validation", 5.0, 1, 0.0, 1.0)]})
    single = summarise_stage(rows, "validation")
    assert single[0]["sd_return_pct"] is None
    assert summarise_stage(rows, "testing") == []


def test_write_csv_writes_header_rows_and_an_empty_file_for_no_rows(tmp_path: Path) -> None:
    populated = tmp_path / "rows.csv"
    empty = tmp_path / "empty.csv"

    _write_csv(populated, [{"arm": "setup_m1", "trades": 3}])
    _write_csv(empty, [])

    assert populated.read_text(encoding="utf-8").splitlines() == ["arm,trades", "setup_m1,3"]
    assert empty.read_text(encoding="utf-8") == ""


def test_summary_of_a_run_without_stage_artifacts_writes_only_the_empty_outcome_table(
    tmp_path: Path,
) -> None:
    written = write_stage_summary(tmp_path / "run", tmp_path / "out")

    assert [path.name for path in written] == ["stage_outcomes.csv"]
    assert written[0].read_text(encoding="utf-8") == ""


def test_command_line_writes_outputs_for_a_run_root_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main([str(tmp_path / "run"), str(tmp_path / "out")])

    printed = capsys.readouterr().out.splitlines()
    assert status == 0
    assert printed == [str(tmp_path / "out" / "stage_outcomes.csv")]
