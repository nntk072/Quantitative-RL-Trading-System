from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from evaluation.plotting.diagnostics.normaliser_drift import plot_top_drift  # noqa: E402


def _frame(size: int) -> pd.DataFrame:
    return pd.DataFrame(
        {"feature": [f"f{i}" for i in range(size)], "dev_max": [float(i) for i in range(size)]}
    )


def test_each_panel_shows_at_most_top_n_features():
    fig = plot_top_drift(
        {"a": _frame(20), "b": _frame(3)}, title="Drift", xlabel="dev max |z|", top_n=5
    )
    assert len(fig.axes[0].patches) == 5
    assert len(fig.axes[1].patches) == 3


def test_missing_columns_are_reported_by_panel_name():
    with pytest.raises(ValueError, match="missing columns"):
        plot_top_drift({"arm": pd.DataFrame({"feature": ["x"]})}, title="Drift", xlabel="z")


def test_top_n_must_be_positive():
    with pytest.raises(ValueError, match="top_n"):
        plot_top_drift({"a": _frame(2)}, title="Drift", xlabel="z", top_n=0)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
