from __future__ import annotations

import matplotlib
import pytest  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.plotting.data.dataset_profile import (  # noqa: E402
    Marker,
    SplitSpan,
    log_returns_pct,
    plot_feature_grid,
    plot_quality_table,
    plot_return_shape,
    plot_split_timeline,
    plot_spread_histogram,
)


def test_log_returns_are_percent_changes_of_log_close():
    close = pd.Series([100.0, 101.0, 99.0])
    returns = log_returns_pct(close)
    np.testing.assert_allclose(returns.to_numpy(), [np.log(1.01) * 100, np.log(99 / 101) * 100])


def test_return_shape_title_states_how_many_returns_fell_outside_the_display_range():
    rng = np.random.default_rng(0)
    fig = plot_return_shape(pd.Series(rng.normal(size=2000)), title="Shape")
    title = fig.axes[0].get_title(loc="left")
    assert "returns outside the display range" in title
    outside = int(title.split("(")[1].split(" ")[0].replace(",", ""))
    assert 1 <= outside <= 60


def test_spread_histogram_builds_on_finite_values_only():
    fig = plot_spread_histogram(pd.Series([1.0, 1.2, np.nan, 1.1, 1.3]), title="Spread")
    assert fig.axes[0].get_yscale() == "log"


def test_feature_grid_switches_off_unused_panels():
    frame = pd.DataFrame(np.arange(50.0).reshape(10, 5), columns=list("abcde"))
    fig = plot_feature_grid(frame, title="Grid", ncols=4)
    assert len(fig.axes) == 8
    assert not fig.axes[-1].axison


def test_quality_table_renders_metrics_by_group():
    table = pd.DataFrame({"train": [10, 0], "test": [5, 1]}, index=["rows", "gaps"])
    fig = plot_quality_table(table, title="Quality")
    # Metrics are rows 1-2 ("rows", "gaps"); groups are columns 0-1 ("train", "test").
    cells = fig.axes[0].tables[0].get_celld()
    assert cells[(1, 0)].get_text().get_text() == "10"
    assert cells[(1, 1)].get_text().get_text() == "5"
    assert cells[(2, 0)].get_text().get_text() == "0"
    assert cells[(2, 1)].get_text().get_text() == "1"


def test_split_timeline_spans_the_requested_period():
    fig = plot_split_timeline(
        [
            SplitSpan("train", "2025-01-02", "2025-12-20", "#0072B2"),
            SplitSpan("test", "2026-01-02", "2026-10-17", "#E69F00"),
        ],
        origin="2024-12-30",
        end="2026-10-17",
        markers=[Marker("2025-10-17", "fit cut")],
        title="Split",
    )
    ax = fig.axes[0]
    assert ax.get_xlim()[1] >= (pd.Timestamp("2026-10-17") - pd.Timestamp("2024-12-30")).days
    plt.close(fig)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_bars_per_day_and_monthly_gap_share():
    from evaluation.plotting.data.dataset_profile import bars_per_day, gap_share_by_month

    index = pd.to_datetime(["2025-01-02 10:00", "2025-01-02 10:01", "2025-02-03 09:00"])
    bars = pd.DataFrame({"gap_flag": [True, False, True]}, index=index)
    assert bars_per_day(bars).to_dict() == {
        pd.Timestamp("2025-01-02"): 2,
        pd.Timestamp("2025-02-03"): 1,
    }
    shares = gap_share_by_month(bars)
    assert shares.to_numpy().tolist() == [0.5, 1.0]


def test_bar_quality_summary_has_metrics_as_rows_and_files_as_columns():
    from evaluation.plotting.data.dataset_profile import bar_quality_summary

    index = pd.to_datetime(["2025-01-02 10:00", "2025-01-02 10:01"])
    frame = pd.DataFrame({"close": [1.0, np.nan], "gap_flag": [False, True]}, index=index)
    summary = bar_quality_summary({"train": frame})
    assert list(summary.columns) == ["train"]
    assert summary.loc["missing close", "train"] == 1
    assert summary.loc["gap-flagged", "train"] == 1
    assert summary.loc["rows", "train"] == 2


def test_feature_families_count_timeframe_prefixes():
    from evaluation.plotting.data.dataset_profile import plot_feature_families

    columns = ["ret_1", "ret_5", "M1_atr", "M10_atr", "H1_trend", "close"]
    fig = plot_feature_families(columns, title="Families")
    assert "6 columns" in fig.axes[0].get_title(loc="left")
    labels = [t.get_text() for t in fig.axes[1].get_xticklabels()]
    assert labels == ["M1", "M10", "H1", "none"]
