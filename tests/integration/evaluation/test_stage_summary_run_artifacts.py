"""Stage summary reads a run's ``evaluations/stages.json`` artifacts and writes its CSV outputs."""

from __future__ import annotations

import csv
from pathlib import Path

from evaluation.reporting.stage_summary import read_stage_records, write_stage_summary

FIXTURE_RUN = Path(__file__).resolve().parents[2] / "fixtures" / "evaluation" / "stage_summary"


def test_stage_records_are_read_per_key_and_stage() -> None:
    records = read_stage_records(FIXTURE_RUN)

    assert set(records) == {"price_only_m1__seed42"}
    assert [stage["name"] for stage in records["price_only_m1__seed42"]] == [
        "validation",
        "testing",
    ]


def test_stage_summary_writes_per_key_rows_and_one_summary_per_stage(tmp_path: Path) -> None:
    written = write_stage_summary(FIXTURE_RUN, tmp_path)

    assert [path.name for path in written] == [
        "stage_outcomes.csv",
        "stage_summary_testing.csv",
        "stage_summary_validation.csv",
        "seed_outcomes_testing.png",
        "seed_outcomes_validation.png",
        "best_seed_by_arm_stage.csv",
        "paired_contrasts.csv",
        "final_checkpoints.csv",
    ]
    with written[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["arm"], row["seed"], row["stage"]) for row in rows] == [
        ("price_only_m1", "42", "validation"),
        ("price_only_m1", "42", "testing"),
    ]
