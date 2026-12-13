"""Caller-level check: framework figure builders publish through the manifest and write its files."""

from __future__ import annotations

import csv

import matplotlib
import pytest  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.plotting.data.dataset_profile import (  # noqa: E402
    log_returns_pct,
    plot_return_shape,
)
from evaluation.plotting.diagnostics.trade_idea_summary import plot_setup_counts  # noqa: E402
from evaluation.plotting.shared.figure_manifest import FigureManifest  # noqa: E402


def test_figure_set_publishes_real_and_example_figures_and_writes_manifest(tmp_path):
    rng = np.random.default_rng(3)
    close = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, 500))))
    rules = pd.DataFrame(
        {
            "setup_family": rng.choice(["po3", "fvg_retest"], size=200),
            "source_timeframe": rng.choice(["M1", "M5"], size=200),
        }
    )
    manifest = FigureManifest()
    manifest.publish(
        plot_return_shape(log_returns_pct(close), title="Log returns"),
        tmp_path / "D3_returns",
        figure_id="D3_returns",
        title="Log returns",
        data_status="real",
        sources=["synthetic bars"],
        period="synthetic",
        formats=("png", "svg"),
    )
    manifest.publish(
        plot_setup_counts(
            rules,
            row_col="setup_family",
            col_col="source_timeframe",
            row_order=["po3", "fvg_retest"],
            col_order=["M1", "M5"],
            title="Counts",
        ),
        tmp_path / "T1_counts",
        figure_id="T1_counts",
        title="Decisions",
        data_status="example",
        sources=["synthetic rules"],
        period="synthetic",
        note="example data",
        formats=("png",),
    )
    csv_path, md_path = manifest.write(tmp_path / "set")

    with csv_path.open(encoding="utf-8") as stream:
        rows = {row["figure_id"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"D3_returns", "T1_counts"}
    assert rows["T1_counts"]["data_status"] == "example"
    assert rows["D3_returns"]["files"] == "D3_returns.png;D3_returns.svg"
    assert (tmp_path / "D3_returns.svg").exists()
    assert (tmp_path / "T1_counts.png").exists()
    assert "| T1_counts | Decisions | example |" in md_path.read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
