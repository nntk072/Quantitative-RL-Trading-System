from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from evaluation.plotting.diagnostics.job_timeline import (  # noqa: E402
    parse_sacct_jobs,
    plot_job_timeline,
)

NOW = pd.Timestamp("2026-12-12 12:00")
TEXT = "\n".join(
    [
        "101|2026-12-11T01:00:00|Unknown|RUNNING",
        "102|2026-12-11T21:00:00|2026-12-12T05:00:00|TIMEOUT",
        "103|None|None|CANCELLED by 42",
        "104|Unknown|Unknown|PENDING",
    ]
)


def test_jobs_without_a_start_time_are_skipped_and_reported():
    timeline = parse_sacct_jobs(TEXT, now=NOW)
    assert timeline.skipped == ("103", "104")
    assert list(timeline.jobs["job"]) == ["101", "102"]


def test_running_jobs_end_at_the_supplied_clock_and_labels_are_applied():
    timeline = parse_sacct_jobs(TEXT, labels={"101": "CPU shell"}, now=NOW)
    running = timeline.jobs.set_index("job").loc["101"]
    assert running["end"] == NOW
    assert running["label"] == "CPU shell"
    assert timeline.jobs.set_index("job").loc["102", "label"] == "102"


def test_malformed_accounting_lines_are_rejected():
    with pytest.raises(ValueError, match="expected JobID"):
        parse_sacct_jobs("101|2026-12-11T01:00:00", now=NOW)


def test_timeline_renders_one_bar_per_drawable_job():
    timeline = parse_sacct_jobs(TEXT, now=NOW)
    fig = plot_job_timeline(timeline.jobs, title="Jobs", xlabel="time")
    assert len(fig.axes[0].patches) == 2


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
