from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from evaluation.plotting.shared.review_pdf import (  # noqa: E402
    INDEX_ROWS_PER_PAGE,
    ReviewFigure,
    write_review_pdf,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _png(path, label):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    ax.set_title(label)
    fig.savefig(path)
    plt.close(fig)
    return path


def _figures(tmp_path, count):
    return [
        ReviewFigure(
            figure_id=f"F{i}_example",
            title=f"Figure {i}",
            data_status="example" if i == 0 else "real",
            period="train 2025",
            note="",
            image=_png(tmp_path / f"F{i}.png", f"figure {i}"),
        )
        for i in range(count)
    ]


def _page_count(pdf):
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF")
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def test_pdf_has_index_pages_then_one_page_per_figure(tmp_path):
    figures = _figures(tmp_path, 3)

    pdf = write_review_pdf(figures, tmp_path / "review.pdf")

    assert _page_count(pdf) == 1 + 3


def test_index_spills_onto_extra_pages_when_figures_exceed_one_page(tmp_path):
    count = INDEX_ROWS_PER_PAGE + 1
    figures = _figures(tmp_path, count)

    pdf = write_review_pdf(figures, tmp_path / "review.pdf")

    assert _page_count(pdf) == 2 + count


def test_empty_figure_set_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one figure"):
        write_review_pdf([], tmp_path / "review.pdf")


def test_missing_image_is_named_in_the_error(tmp_path):
    missing = ReviewFigure("X_missing", "Missing", "real", "train 2025", "", tmp_path / "no.png")

    with pytest.raises(FileNotFoundError, match="X_missing"):
        write_review_pdf([missing], tmp_path / "review.pdf")
