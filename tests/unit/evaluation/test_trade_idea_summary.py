from __future__ import annotations

import matplotlib
import pytest  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle

from evaluation.plotting.diagnostics.trade_idea_summary import (  # noqa: E402
    baseline_net_r,
    plot_cell_sizes,
    plot_cumulative_vs_baseline,
    plot_labelled_values,
    plot_net_r_by_group,
    plot_setup_counts,
)


def test_baseline_net_r_uses_the_framework_cost_convention():
    frame = pd.DataFrame({"gross": [1.0], "stop": [2.0], "cost": [0.5]})
    value = baseline_net_r(frame, gross_col="gross", stop_col="stop", cost_col="cost")
    np.testing.assert_allclose(value.to_numpy(), [(1.0 * 2.0 - 0.5) / (2.0 + 0.25)])


def test_setup_counts_follow_the_requested_order():
    frame = pd.DataFrame({"family": ["po3", "fvg", "po3"], "tf": ["M5", "M1", "M1"]})
    fig = plot_setup_counts(
        frame,
        row_col="family",
        col_col="tf",
        row_order=["fvg", "po3"],
        col_order=["M1", "M5"],
        title="Counts",
    )
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["M1", "M5"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["FVG", "PO3"]


def test_net_r_by_group_draws_one_panel_per_named_frame():
    frame = pd.DataFrame({"family": ["a", "a", "b"], "net": [0.1, -0.2, 0.3]})
    fig = plot_net_r_by_group(
        {"train": frame, "test": frame},
        group_col="family",
        value_col="net",
        order=["a", "b"],
        title="Net",
    )
    assert len(fig.axes) == 2


def test_cumulative_curves_are_summed_in_time_order_whatever_the_row_order():
    times = pd.Series(pd.to_datetime(["2025-01-03", "2025-01-01", "2025-01-02"]))
    strategy = pd.Series([3.0, 1.0, 2.0])
    baseline = pd.Series([0.0, 1.0, -1.0])
    fig = plot_cumulative_vs_baseline(
        times, strategy, baseline, title="C", strategy_label="setup", baseline_label="random"
    )
    strategy_line = fig.axes[0].get_lines()[0]
    np.testing.assert_allclose(np.asarray(strategy_line.get_ydata(), dtype=float), [1.0, 3.0, 6.0])


def test_cell_sizes_title_counts_cells_meeting_the_minimum():
    cells = pd.DataFrame({"n": [10, 250, 300]})
    fig = plot_cell_sizes(cells, min_cell_n=200, title="Cells")
    assert "2 of 3 cells meet the minimum" in fig.axes[0].get_title(loc="left")


def test_labelled_values_add_a_reference_line_when_given():
    table = pd.DataFrame({"label": ["gross", "net"], "value": [0.27, 0.07]})
    fig = plot_labelled_values(
        table,
        label_col="label",
        value_col="value",
        title="Edge",
        ylabel="R",
        reference=-0.417,
        reference_label="unconditional",
    )
    assert any(
        np.asarray(line.get_ydata(), dtype=float)[0] == -0.417 for line in fig.axes[0].get_lines()
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_labelled_values_widen_with_more_bars():
    narrow = plot_labelled_values(
        pd.DataFrame({"label": ["a", "b"], "value": [1.0, 2.0]}),
        label_col="label",
        value_col="value",
        title="t",
        ylabel="v",
    )
    wide = plot_labelled_values(
        pd.DataFrame({"label": [f"l{i}" for i in range(30)], "value": range(30)}),
        label_col="label",
        value_col="value",
        title="t",
        ylabel="v",
    )
    assert wide.get_size_inches()[0] > narrow.get_size_inches()[0]


def test_horizontal_labelled_values_put_labels_down_the_side():
    fig = plot_labelled_values(
        pd.DataFrame({"label": ["long_label_a", "long_label_b"], "value": [-0.3, -0.1]}),
        label_col="label",
        value_col="value",
        title="t",
        ylabel="mean R",
        horizontal=True,
    )
    ax = fig.axes[0]
    assert [bar.get_width() for bar in ax.patches if isinstance(bar, Rectangle)] == [-0.3, -0.1]
    assert ax.get_xlabel() == "mean R"
    assert ax.yaxis_inverted()
