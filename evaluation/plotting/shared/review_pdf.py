"""Assemble a figure set into one review PDF: an index followed by one figure per page.

Each page keeps the figure's id, title and data status, so a reviewer can read the whole set in
one file. Pages are rasters of the rendered PNGs; the per-figure PNG, PDF and SVG files remain the
publication outputs.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread

from evaluation.plotting.shared.figure_output import (
    DENSE_SIZE,
    NOTE_SIZE,
    SUPTITLE_SIZE,
    TITLE_SIZE,
    figure_style,
)

PAGE_SIZE = (11.0, 8.5)
INDEX_ROWS_PER_PAGE = 36


@dataclass(frozen=True)
class ReviewFigure:
    """One figure to place in the review PDF."""

    figure_id: str
    title: str
    data_status: str
    period: str
    note: str
    image: Path


@figure_style
def _index_page(figures: Sequence[ReviewFigure], heading: str) -> Figure:
    """Build one index page listing figure ids, statuses, periods and titles.

    Args:
        figures: Figures listed on this page.
        heading: Heading printed at the top.

    Returns:
        The page figure.
    """
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(0.03, 0.96, heading, fontsize=SUPTITLE_SIZE, fontweight="bold", va="top")
    lines = [
        f"{item.figure_id:<38} {item.data_status:<10} {item.period:<22} {item.title}"
        for item in figures
    ]
    fig.text(0.03, 0.91, "\n".join(lines), family="monospace", fontsize=DENSE_SIZE, va="top")
    return fig


@figure_style
def _figure_page(item: ReviewFigure) -> Figure:
    """Build one page showing a figure with its id, title and status.

    Args:
        item: Figure to show.

    Returns:
        The page figure.
    """
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        0.02,
        0.975,
        f"{item.figure_id}: {item.title}",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        va="top",
    )
    axis = fig.add_axes((0.02, 0.09, 0.96, 0.84))
    axis.imshow(imread(item.image))
    axis.axis("off")
    footer = f"data status: {item.data_status}   period: {item.period}"
    if item.note:
        footer += "\n" + textwrap.fill(item.note, 170)
    fig.text(0.02, 0.03, footer, fontsize=NOTE_SIZE, va="bottom")
    return fig


def write_review_pdf(
    figures: Sequence[ReviewFigure],
    out_pdf: str | Path,
    *,
    heading: str = "Figure review set",
) -> Path:
    """Write the index pages and one page per figure into ``out_pdf``.

    Args:
        figures: Figures in review order. Each image must exist.
        out_pdf: Destination PDF path; its parent directory must exist.
        heading: Title printed on the first index page.

    Returns:
        The written PDF path.

    Raises:
        ValueError: If no figures are given.
        FileNotFoundError: If a figure's image is missing.
    """
    if not figures:
        raise ValueError("a review PDF needs at least one figure")
    for item in figures:
        if not item.image.is_file():
            raise FileNotFoundError(f"{item.figure_id}: image not found at {item.image}")
    path = Path(out_pdf)
    with PdfPages(path) as pdf:
        for start in range(0, len(figures), INDEX_ROWS_PER_PAGE):
            chunk = figures[start : start + INDEX_ROWS_PER_PAGE]
            index = _index_page(chunk, heading if start == 0 else f"{heading} (continued)")
            pdf.savefig(index)
            plt.close(index)
        for item in figures:
            page = _figure_page(item)
            pdf.savefig(page)
            plt.close(page)
        pdf.infodict()["Title"] = heading
    return path
