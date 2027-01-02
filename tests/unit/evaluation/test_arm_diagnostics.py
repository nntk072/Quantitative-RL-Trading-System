from __future__ import annotations

import matplotlib
import pytest  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.plotting.performance.arm_diagnostics import (  # noqa: E402
    arm_summary_table,
    drawdown_series,
    plot_daily_change_by_arm,
    plot_drawdown_by_arm,
)


def _equity() -> pd.Series:
    index = pd.date_range("2025-01-01", periods=4, freq="D")
    return pd.Series([1.0, 2.0, 1.5, 3.0], index=index)


def test_drawdown_is_measured_from_the_running_peak():
    np.testing.assert_allclose(drawdown_series(_equity()).to_numpy(), [0.0, 0.0, -0.25, 0.0])


def test_drawdown_plot_has_one_line_per_arm():
    fig = plot_drawdown_by_arm({"control": _equity(), "setup": _equity()}, title="DD")
    assert len(fig.axes[0].get_lines()) == 2


def test_daily_change_plot_has_one_panel_per_arm():
    fig = plot_daily_change_by_arm({"control": _equity(), "setup": _equity()}, title="Daily")
    assert len(fig.axes) == 2


def test_summary_table_takes_arms_as_columns():
    fig = arm_summary_table(
        {
            "control": {"status": "FAIL", "change": "+177%"},
            "setup": {"status": "PASS", "change": "+30%"},
        },
        title="Arms",
    )
    # Header is row 0, metrics are rows 1-2 ("status", "change"), arms are columns 0-1.
    cells = fig.axes[0].tables[0].get_celld()
    assert cells[(1, 0)].get_text().get_text() == "FAIL"
    assert cells[(1, 1)].get_text().get_text() == "PASS"
    assert cells[(2, 0)].get_text().get_text() == "+177%"
    assert cells[(2, 1)].get_text().get_text() == "+30%"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
