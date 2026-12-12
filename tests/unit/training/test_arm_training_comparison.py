from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from training.reporting.arm_training_comparison import (  # noqa: E402
    find_arm_artifacts,
    plot_learning_curves_by_arm,
    plot_reward_components,
    plot_selection_shares,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_learning_curves_drop_missing_points_per_arm():
    curves = {
        "control": pd.DataFrame(
            {"timestep": [1, 2, 3], "rollout/reward_mean": [0.1, np.nan, -0.2]}
        ),
        "setup": pd.DataFrame({"timestep": [1, 2], "rollout/reward_mean": [0.0, 0.3]}),
    }
    fig = plot_learning_curves_by_arm(curves, title="Learning")
    arm_lines = {
        line.get_label(): line
        for line in fig.axes[0].get_lines()
        if line.get_label() in {"Control campaign", "setup"}
    }
    assert set(arm_lines) == {"Control campaign", "setup"}
    assert np.asarray(arm_lines["Control campaign"].get_xdata(), dtype=float).tolist() == [1.0, 3.0]


def test_reward_components_have_one_panel_per_arm_and_draw_only_present_columns():
    panels = {
        "control": pd.DataFrame(
            {"timestep": [1, 2], "pnl_per_1k": [1.0, 2.0], "breach_per_1k": [0.0, 0.0]}
        ),
        "setup": pd.DataFrame({"timestep": [1, 2], "pnl_per_1k": [0.5, 0.1]}),
    }
    fig = plot_reward_components(
        panels, ["pnl_per_1k", "equity_growth_per_1k", "breach_per_1k"], title="Parts"
    )
    assert len(fig.axes) == 2
    labels = {
        line.get_label()
        for line in fig.axes[0].get_lines()
        if not str(line.get_label()).startswith("_")
    }
    assert labels == {"PnL per 1,000 steps", "Breaches per 1,000 steps"}


def test_reward_components_need_at_least_one_requested_column():
    with pytest.raises(ValueError, match="none of the requested reward columns"):
        plot_reward_components(
            {"control": pd.DataFrame({"timestep": [1]})}, ["pnl_per_1k"], title="Parts"
        )


def test_selection_shares_sum_to_one_and_skip_checkpoints_without_counts():
    frame = pd.DataFrame(
        {
            "timestep": [1, 2, 3],
            "trade_setup/selected_idea/po3_count": [3, 0, 1],
            "trade_setup/selected_idea/fvg_retest_count": [1, 0, 1],
        }
    )
    fig = plot_selection_shares(
        {"setup_m1": frame}, prefix="trade_setup/selected_idea/", title="Selections"
    )
    ax = fig.axes[0]
    assert len(ax.collections) == 2
    top_band = np.asarray(ax.collections[-1].get_paths()[0].vertices, dtype=float)
    assert top_band[:, 1].max() == pytest.approx(1.0)
    assert set(np.round(top_band[:, 0]).tolist()) == {1.0, 3.0}


def test_selection_shares_need_matching_columns():
    with pytest.raises(ValueError, match="no columns start with"):
        plot_selection_shares(
            {"control": pd.DataFrame({"timestep": [1]})},
            prefix="trade_setup/selected_idea/",
            title="Selections",
        )


def test_find_arm_artifacts_reports_missing_files_as_none(tmp_path):
    (tmp_path / "training").mkdir()
    (tmp_path / "training" / "equity.csv").write_text("equity\n1\n", encoding="utf-8")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "learning_diagnostics.csv").write_text("timestep\n1\n", encoding="utf-8")
    artifacts = find_arm_artifacts(tmp_path)
    assert artifacts.equity == tmp_path / "training" / "equity.csv"
    assert artifacts.diagnostics == tmp_path / "model" / "learning_diagnostics.csv"
    assert artifacts.training_log is None
    assert artifacts.dashboard is None


def test_learning_curves_leave_out_arms_without_the_column():
    curves = {
        "control": pd.DataFrame({"timestep": [1, 2], "rollout/reward_mean": [0.1, 0.2]}),
        "setup": pd.DataFrame({"timestep": [1, 2], "trade_setup/no_trade_rate": [0.5, 0.25]}),
    }
    fig = plot_learning_curves_by_arm(
        curves, title="No-trade", value_col="trade_setup/no_trade_rate"
    )
    labelled = [
        line.get_label()
        for line in fig.axes[0].get_lines()
        if not str(line.get_label()).startswith("_")
    ]
    assert labelled == ["setup"]


def test_learning_curves_need_the_column_in_at_least_one_arm():
    with pytest.raises(ValueError, match="none of the arms has the column"):
        plot_learning_curves_by_arm(
            {"control": pd.DataFrame({"timestep": [1]})},
            title="No-trade",
            value_col="trade_setup/no_trade_rate",
        )
