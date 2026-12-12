from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from training.reporting.training_curves import plot_mode_means  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_mode_means_plot_the_exit_head_that_the_diagnostics_log_writes():
    frame = pd.DataFrame({"timestep": [1, 2, 3], "action/exit_mean": [0.1, 0.2, 0.15]})

    assert plot_mode_means(frame) is not None


def test_mode_means_are_none_when_no_mode_column_exists():
    frame = pd.DataFrame({"timestep": [1, 2], "train/loss": [0.5, 0.4]})

    assert plot_mode_means(frame) is None
