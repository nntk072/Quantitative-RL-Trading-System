"""Tests for the final-window averages and per-arm aggregation of training diagnostics."""

from __future__ import annotations

from typing import Any

import pytest

from evaluation.reporting.learning_diagnostics import arm_diagnostics, final_window_means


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
