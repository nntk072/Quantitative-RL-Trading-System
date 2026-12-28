"""Tests for the per-arm summary of stage outcomes across seeds."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from evaluation.reporting.stage_summary import (
    _write_csv,
    arm_and_seed,
    arm_display_name,
    arm_rank,
    best_seed_rows,
    final_checkpoint_rows,
    main,
    metric_file_rows,
    paired_seed_contrasts,
    plot_seed_outcomes,
    read_stage_records,
    stage_outcome_rows,
    summarise_selector_runs,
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

    assert [path.name for path in written] == [
        "stage_outcomes.csv",
        "best_seed_by_arm_stage.csv",
        "paired_contrasts.csv",
        "final_checkpoints.csv",
    ]
    assert all(path.read_text(encoding="utf-8") == "" for path in written)


def test_command_line_writes_outputs_for_a_run_root_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main([str(tmp_path / "run"), str(tmp_path / "out")])

    printed = capsys.readouterr().out.splitlines()
    assert status == 0
    assert printed == [
        str(tmp_path / "out" / name)
        for name in (
            "stage_outcomes.csv",
            "best_seed_by_arm_stage.csv",
            "paired_contrasts.csv",
            "final_checkpoints.csv",
        )
    ]


def test_best_seed_is_the_highest_return_per_arm_and_stage_with_ties_to_the_lowest_seed() -> None:
    stages = {
        "setup_m1__seed43": [_record("validation", 2.0, 10, 0.01, 1.5)],
        "setup_m1__seed42": [_record("validation", 2.0, 12, 0.02, 1.4)],
        "setup_m1__seed44": [_record("validation", -3.0, 20, 0.03, 0.5)],
    }
    (row,) = best_seed_rows(stage_outcome_rows(stages))

    assert (row["arm"], row["stage"], row["best_seed"]) == ("setup_m1", "validation", 42)
    assert row["n_trades"] == 12


def test_final_checkpoint_rows_hash_each_final_checkpoint_and_skip_missing_ones(
    tmp_path: Path,
) -> None:
    model = tmp_path / "runs/attempts/setup_m1__seed42/attempt1/a/b/model"
    model.mkdir(parents=True)
    (model / "ppo_final.zip").write_bytes(b"abc")
    (tmp_path / "runs/attempts/setup_m1__seed43/attempt1/a/b/model").mkdir(parents=True)

    (row,) = final_checkpoint_rows(tmp_path)

    assert (row["key"], row["arm"], row["seed"], row["bytes"]) == (
        "setup_m1__seed42",
        "setup_m1",
        42,
        3,
    )
    assert row["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert row["checkpoint"].endswith("model/ppo_final.zip")


def test_seed_outcome_figure_is_written_and_a_missing_stage_is_rejected(tmp_path: Path) -> None:
    rows = stage_outcome_rows(
        {
            "setup_m1__seed42": [_record("validation", 2.0, 10, 0.01, 1.5)],
            "setup_m1__seed43": [_record("validation", -1.0, 20, 0.03, 0.5)],
            "price_only_m1__seed42": [_record("validation", 1.0, 30, 0.02, 1.1)],
        }
    )
    path = plot_seed_outcomes(rows, "validation", tmp_path / "sub" / "seeds.png")

    assert path.is_file() and path.stat().st_size > 0
    with pytest.raises(ValueError, match="no rows for stage"):
        plot_seed_outcomes(rows, "testing", tmp_path / "none.png")


def _write_stages(run_root: Path, key: str) -> None:
    folder = run_root / "runs/attempts" / key / "attempt1/a/b/evaluations"
    folder.mkdir(parents=True)
    (folder / "stages.json").write_text('{"stages": [{"stage": "validation"}]}', encoding="utf-8")


def test_stage_records_merge_follow_up_runs_and_reject_a_key_in_two_runs(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _write_stages(first, "setup_m1__seed42")
    _write_stages(second, "setup_m1__seed43")

    assert sorted(read_stage_records(first, second)) == ["setup_m1__seed42", "setup_m1__seed43"]

    _write_stages(second, "setup_m1__seed42")
    with pytest.raises(ValueError, match="more than one run root"):
        read_stage_records(first, second)


def test_final_checkpoints_name_the_run_folder_that_holds_each_key(tmp_path: Path) -> None:
    for run, seed in (("first", 42), ("second", 43)):
        model = tmp_path / run / f"runs/attempts/setup_m1__seed{seed}/attempt1/a/b/model"
        model.mkdir(parents=True)
        (model / "ppo_final.zip").write_bytes(b"abc")

    rows = final_checkpoint_rows(tmp_path / "first", tmp_path / "second")

    assert [(row["seed"], row["run"]) for row in rows] == [(42, "first"), (43, "second")]


def test_arm_display_names_replace_identifiers_and_order_the_study_arms() -> None:
    assert arm_display_name("price_only_m1") == "P · Price only"
    assert arm_display_name("setup_mtf_completed_history") == "C · Cross-timeframe, complete"
    assert arm_display_name("some_new_arm") == "Some new arm"
    arms = ["setup_mtf_completed_history", "other", "price_only_m1", "setup_m1"]
    assert sorted(arms, key=arm_rank) == [
        "price_only_m1",
        "setup_m1",
        "setup_mtf_completed_history",
        "other",
    ]


def test_paired_contrasts_report_the_seed_matched_difference_and_the_exact_sign_flip_p_value() -> (
    None
):
    returns = {"setup_m1": [1.0, 2.0, 3.0], "price_only_m1": [0.0, 0.0, 0.0]}
    rows = [
        {"arm": arm, "seed": 42 + i, "stage": "validation", "total_return_pct": value}
        for arm, values in returns.items()
        for i, value in enumerate(values)
    ]

    result = paired_seed_contrasts(rows, [("setup_m1", "price_only_m1")], bootstrap_samples=200)

    assert len(result) == 1
    row = result[0]
    assert row["seeds"] == 3
    assert row["mean_difference_pct"] == pytest.approx(2.0)
    assert row["standard_error_pct"] == pytest.approx(1.0 / math.sqrt(3))
    assert row["first_above_second"] == 3
    # Only the all-positive and all-negative assignments reach the observed mean of 2.
    assert row["sign_flip_p"] == pytest.approx(2 / 8)
    assert row["bootstrap_low_pct"] <= 2.0 <= row["bootstrap_high_pct"]


def test_paired_contrasts_skip_pairs_without_two_shared_seeds() -> None:
    rows = [
        {"arm": "setup_m1", "seed": 42, "stage": "testing", "total_return_pct": 1.0},
        {"arm": "price_only_m1", "seed": 43, "stage": "testing", "total_return_pct": 2.0},
    ]

    assert paired_seed_contrasts(rows, [("setup_m1", "price_only_m1")]) == []


def _metrics(path: Path, ret: float, breaches: int = 0) -> None:
    path.parent.mkdir(parents=True)
    payload = {
        "total_return_pct": ret,
        "n_trades": 2,
        "max_drawdown": 0.01,
        "profit_factor": 1.2,
        "breach_count": breaches,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ledger(run_dir: Path, decided_at: str) -> None:
    pd.DataFrame(
        [
            {
                "type": "open",
                "primary_idea": "po3",
                "primary_setup_timeframe": "M30",
                "primary_direction": 1,
                "trade_setup_decision_time": decided_at,
            }
        ]
    ).to_csv(run_dir / "trade_fill_event_ledger.csv", index=False)


def _pool() -> pd.DataFrame:
    base = {
        "split_tag": "testing",
        "setup_family": "po3",
        "source_timeframe": "M30",
        "direction": 1,
        "outcome_status": "filled_resolved",
    }
    return pd.DataFrame(
        [
            {**base, "decision_at": "2026-01-05T14:00:00.500000+00:00", "net_r": 1.0},
            {**base, "decision_at": "2026-01-05T15:00:00+00:00", "net_r": -1.0},
        ]
    )


def test_metric_files_take_the_seed_from_the_key_folder_or_number_the_runs(tmp_path: Path) -> None:
    keyed = tmp_path / "setup_m1__seed44" / "testing" / "stage_metrics.json"
    _metrics(keyed, 1.0)
    first = tmp_path / "a" / "random_eligible_setup" / "metrics.json"
    second = tmp_path / "b" / "random_eligible_setup" / "metrics.json"
    _metrics(first, -1.0, breaches=1)
    _metrics(second, 3.0)

    rows = metric_file_rows([second, keyed, first], "testing")

    assert [(row["arm"], row["seed"]) for row in rows] == [
        ("random_eligible_setup", 0),
        ("random_eligible_setup", 1),
        ("setup_m1", 44),
    ]
    reference = summarise_stage(rows, "testing")[0]
    assert reference["mean_return_pct"] == pytest.approx(1.0)
    assert reference["breached_seeds"] == 1


def test_run_rows_compare_entered_and_skipped_candidates(tmp_path: Path) -> None:
    path = tmp_path / "policy" / "metrics.json"
    _metrics(path, 1.0)
    _ledger(path.parent, "2026-01-05T14:03:00+00:00")

    row = metric_file_rows([path], "testing", candidate_pool=_pool())[0]

    assert (row["entries"], row["unmatched_entries"], row["selected_share"]) == (1, 0, 0.5)
    assert (row["mean_net_r_selected"], row["mean_net_r_skipped"]) == (1.0, -1.0)


def test_selector_runs_are_averaged_over_seeds(tmp_path: Path) -> None:
    for seed, selected in ((42, 0.5), (43, None)):
        run = tmp_path / f"seed{seed}"
        (run / "account_paths" / "testing").mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "arm_id": "b_gbdt",
                    "split": "testing",
                    "selection_rate": 0.2,
                    "mean_net_r_selected": selected,
                    "mean_net_r_skipped": -0.4,
                    "d_sel": None,
                }
            ]
        ).to_csv(run / "meta_labeling_results.csv", index=False)
        pd.DataFrame([{"arm_id": "b_gbdt", "split": "testing", "roc_auc": 0.5}]).to_csv(
            run / "classifier_metrics.csv", index=False
        )
        pd.DataFrame(
            [
                {
                    "arm_id": "b_gbdt",
                    "split": "testing",
                    "total_return_pct": float(seed - 42),
                    "n_trades": 3,
                    "max_drawdown": 0.02,
                    "profit_factor": None,
                    "breach_count": 0,
                    "ruin_event_observed": False,
                }
            ]
        ).to_csv(run / "account_paths" / "testing" / "supervised_account_summary.csv", index=False)

    selection, account = summarise_selector_runs([tmp_path / "seed42", tmp_path / "seed43"])

    assert selection[0]["seeds"] == 2
    assert selection[0]["selecting_seeds"] == 1
    assert selection[0]["mean_net_r_selected"] == pytest.approx(0.5)
    assert selection[0]["d_sel"] is None
    assert account[0]["mean_return_pct"] == pytest.approx(0.5)
    assert account[0]["breached_seeds"] == 0


def test_command_line_writes_run_summaries_and_rejects_an_empty_glob(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "policy" / "metrics.json"
    _metrics(path, 1.0)
    _ledger(path.parent, "2026-01-05T14:03:00+00:00")
    _pool().to_csv(tmp_path / "candidate_pool.csv", index=False)
    out = tmp_path / "out"

    assert (
        main(
            [
                str(out),
                "--runs",
                f"testing={tmp_path}/runs/*/metrics.json",
                "--candidate-pool",
                str(tmp_path / "candidate_pool.csv"),
            ]
        )
        == 0
    )
    summary = pd.read_csv(out / "run_summary.csv")
    assert summary.loc[0, "selected_share"] == 0.5
    with pytest.raises(SystemExit):
        main([str(out), "--runs", f"testing={tmp_path}/none/*.json"])
