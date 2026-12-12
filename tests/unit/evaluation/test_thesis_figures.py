from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluation.plotting.diagnostics.observation_scale import (  # noqa: E402
    plot_observation_scale,
)
from evaluation.plotting.diagnostics.trade_idea_cells import plot_cell_expectancy  # noqa: E402
from evaluation.plotting.performance.arm_comparison import (  # noqa: E402
    normalised_equity,
    plot_arm_comparison,
)
from evaluation.plotting.shared.figure_output import save_figure  # noqa: E402


def _figure() -> matplotlib.figure.Figure:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    return fig


def test_save_figure_writes_each_requested_format(tmp_path: Path) -> None:
    written = save_figure(_figure(), tmp_path / "chart.png", formats=("png", "pdf", "svg"))
    assert [path.suffix for path in written] == [".png", ".pdf", ".svg"]
    assert all(path.exists() and path.stat().st_size > 0 for path in written)
    assert written[1].read_bytes().startswith(b"%PDF")
    assert b"<svg" in written[2].read_bytes()


def test_save_figure_rejects_empty_or_unknown_formats(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty subset"):
        save_figure(_figure(), tmp_path / "a.png", formats=())
    with pytest.raises(ValueError, match="non-empty subset"):
        save_figure(_figure(), tmp_path / "a.png", formats=("eps",))


def _cells(eligible_n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n": [eligible_n, eligible_n, 5],
            "net_r": [0.4, -0.2, 0.3],
            "net_1.5_r": [0.1, -0.5, -0.1],
            "pass": [True, False, False],
        }
    )


def test_cell_figure_writes_file_and_refuses_missing_stress_column(tmp_path: Path) -> None:
    cells = _cells(eligible_n=300)
    paths = plot_cell_expectancy(
        cells, tmp_path / "cells.png", min_cell_n=200, stress_multiplier=1.5
    )
    assert paths[0].exists()
    with pytest.raises(ValueError, match="missing columns"):
        plot_cell_expectancy(
            cells.drop(columns=["net_1.5_r"]),
            tmp_path / "bad.png",
            min_cell_n=200,
            stress_multiplier=1.5,
        )


def test_cell_figure_handles_no_eligible_cells(tmp_path: Path) -> None:
    paths = plot_cell_expectancy(
        _cells(eligible_n=10), tmp_path / "none.png", min_cell_n=200, stress_multiplier=1.5
    )
    assert paths[0].exists()


def _observation_table(columns: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    share = rng.random(columns)
    return pd.DataFrame(
        {
            "column": [f"f{i}" for i in range(columns)],
            "train_median_abs": rng.random(columns) + 0.01,
            "dev_max_abs": rng.random(columns) * 5 + 0.01,
            "dev_p99_abs": rng.random(columns),
            "dev_gt_informational_share": np.zeros(columns),
            "dev_sq_share": share / share.sum(),
        }
    )


def test_observation_figure_writes_file_and_checks_inputs(tmp_path: Path) -> None:
    paths = plot_observation_scale(
        _observation_table(40), tmp_path / "obs.png", top_n=10, formats=("png", "pdf")
    )
    assert [path.suffix for path in paths] == [".png", ".pdf"]
    with pytest.raises(ValueError, match="missing columns"):
        plot_observation_scale(
            _observation_table(5).drop(columns=["dev_sq_share"]), tmp_path / "bad.png"
        )
    with pytest.raises(ValueError, match="no columns"):
        plot_observation_scale(_observation_table(5).iloc[:0], tmp_path / "empty.png")


def test_normalised_equity_starts_at_one_and_refuses_zero_start() -> None:
    index = pd.date_range("2025-01-02", periods=4, freq="min")
    norm = normalised_equity(pd.Series([100.0, 110.0, np.nan, 90.0], index=index))
    assert norm.iloc[0] == pytest.approx(1.0)
    assert norm.iloc[-1] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="no usable starting value"):
        normalised_equity(pd.Series([0.0, 1.0], index=index[:2]))


def test_arm_comparison_writes_file_and_checks_arms(tmp_path: Path) -> None:
    index = pd.date_range("2025-01-02", periods=5, freq="min")
    arms = {
        "control": pd.Series([100.0, 99.0, 98.0, 97.0, 96.0], index=index),
        "setup": pd.Series([100.0, 101.0, 103.0, 104.0, 106.0], index=index),
    }
    statuses = {"control": "FAIL_SURVIVAL", "setup": "PASS_ACTIVE"}
    paths = plot_arm_comparison(arms, statuses, tmp_path / "arms.png", formats=("png", "pdf"))
    assert [path.suffix for path in paths] == [".png", ".pdf"]
    with pytest.raises(ValueError, match="no arms"):
        plot_arm_comparison({}, {}, tmp_path / "none.png")
    with pytest.raises(ValueError, match="without a status"):
        plot_arm_comparison(arms, {"control": "FAIL_SURVIVAL"}, tmp_path / "bad.png")
