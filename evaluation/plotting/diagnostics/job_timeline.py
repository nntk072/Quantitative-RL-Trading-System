"""Job timeline figure from scheduler accounting output (``sacct -P`` style).

The parser is pure: callers pass the accounting text and the clock they want running jobs
drawn to. Jobs without a start time (cancelled before running, or still pending) are
returned as ``skipped`` so the caller can report them instead of drawing them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
)

# Accounting placeholders for a missing time: never started, or not yet finished.
_UNSET = frozenset({"", "None", "Unknown"})


@dataclass(frozen=True)
class JobTimeline:
    """Drawable jobs plus the ids that had no start time."""

    jobs: pd.DataFrame
    skipped: tuple[str, ...]


def parse_sacct_jobs(
    text: str,
    *,
    labels: Mapping[str, str] | None = None,
    now: pd.Timestamp,
) -> JobTimeline:
    """Parse ``JobID|Start|End|State`` accounting lines into a timeline table.

    Args:
        text: Output of ``sacct -X -n -P --format=JobID,Start,End,State``.
        labels: Optional job id to display label; unlabelled jobs use their id.
        now: Clock used as the end of jobs that have not finished.

    Returns:
        The drawable jobs and the ids skipped because they never started.

    Raises:
        ValueError: If a line has fewer than four ``|``-separated fields.
    """
    names = dict(labels or {})
    rows: list[dict[str, object]] = []
    skipped: list[str] = []
    for line in text.strip().splitlines():
        fields = line.split("|")
        if len(fields) < 4:
            raise ValueError(f"expected JobID|Start|End|State, got {line!r}")
        job, start, end, state = fields[0], fields[1], fields[2], fields[3]
        if start in _UNSET:
            skipped.append(job)
            continue
        end_stamp = now if end in _UNSET else pd.Timestamp(end)
        rows.append(
            {
                "job": job,
                "label": names.get(job, job),
                "start": pd.Timestamp(start),
                "end": end_stamp,
                "state": state.split(" ")[0],
            }
        )
    frame = pd.DataFrame(rows, columns=["job", "label", "start", "end", "state"])
    return JobTimeline(jobs=frame, skipped=tuple(skipped))


@figure_style
def plot_job_timeline(timeline: pd.DataFrame, *, title: str, xlabel: str) -> Figure:
    """Horizontal bars of job start to end, coloured by final state.

    Args:
        timeline: One row per job with its label, start, end and state.
        title: Figure title.
        xlabel: Label of the time axis.

    Returns:
        The figure.
    """
    colours = {"COMPLETED": OKABE_ITO[2], "RUNNING": OKABE_ITO[0], "TIMEOUT": OKABE_ITO[1]}
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(10.5, 0.7 * len(timeline) + 1.6))
        for index, row in enumerate(timeline.to_dict("records")):
            state = str(row["state"])
            colour = colours.get(
                state, OKABE_ITO[3] if state.startswith("CANCELLED") else OKABE_ITO[4]
            )
            left = mdates.date2num(pd.Timestamp(row["start"]).to_pydatetime())  # type: ignore[no-untyped-call]
            width = mdates.date2num(pd.Timestamp(row["end"]).to_pydatetime()) - left  # type: ignore[no-untyped-call]
            ax.barh(index, width, left=left, color=colour, alpha=0.85)
            ax.text(
                left + width,
                index,
                f"  {row['job']} {state.lower()}",
                va="center",
                fontsize=NOTE_SIZE,
            )
        ax.set_yticks(range(len(timeline)), timeline["label"].tolist())
        ax.invert_yaxis()
        ax.xaxis_date()
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        fig.autofmt_xdate()
    return fig
