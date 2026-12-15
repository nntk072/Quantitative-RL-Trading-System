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
    assert fig.axes


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
