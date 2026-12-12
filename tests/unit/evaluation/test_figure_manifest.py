from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from evaluation.plotting.shared.figure_manifest import (  # noqa: E402
    EXAMPLE_WATERMARK,
    FigureManifest,
    add_example_watermark,
)
from evaluation.plotting.shared.figure_output import save_figure  # noqa: E402


def _figure() -> Figure:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    return fig


def test_publish_writes_each_format_and_records_the_files(tmp_path):
    manifest = FigureManifest()
    paths = manifest.publish(
        _figure(),
        tmp_path / "curve",
        figure_id="curve",
        title="Curve",
        data_status="real",
        sources=["runs/curve.csv"],
        period="train 2025",
        formats=("png", "svg"),
    )
    assert sorted(p.name for p in paths) == ["curve.png", "curve.svg"]
    assert all(p.exists() for p in paths)
    assert manifest.records[0].files == ("curve.png", "curve.svg")


def test_unknown_status_and_missing_sources_are_rejected(tmp_path):
    manifest = FigureManifest()
    with pytest.raises(ValueError, match="unknown data status"):
        manifest.publish(
            _figure(),
            tmp_path / "a",
            figure_id="a",
            title="A",
            data_status="guess",  # type: ignore[arg-type]  # deliberately invalid
            sources=["x"],
            period="p",
        )
    with pytest.raises(ValueError, match="at least one source"):
        manifest.publish(
            _figure(),
            tmp_path / "b",
            figure_id="b",
            title="B",
            data_status="real",
            sources=[],
            period="p",
        )


def test_duplicate_figure_ids_are_rejected(tmp_path):
    manifest = FigureManifest()
    manifest.publish(
        _figure(),
        tmp_path / "c",
        figure_id="c",
        title="C",
        data_status="real",
        sources=["x"],
        period="p",
        formats=("png",),
    )
    with pytest.raises(ValueError, match="duplicate figure id"):
        manifest.publish(
            _figure(),
            tmp_path / "c2",
            figure_id="c",
            title="C",
            data_status="real",
            sources=["x"],
            period="p",
            formats=("png",),
        )


def test_example_figures_carry_the_watermark(tmp_path):
    fig = _figure()
    manifest = FigureManifest()
    manifest.publish(
        fig,
        tmp_path / "ex",
        figure_id="ex",
        title="Ex",
        data_status="example",
        sources=["synthetic"],
        period="none",
        formats=("png",),
    )
    assert any(text.get_text() == EXAMPLE_WATERMARK for text in fig.texts)


def test_real_figures_are_not_watermarked(tmp_path):
    fig = _figure()
    FigureManifest().publish(
        fig,
        tmp_path / "re",
        figure_id="re",
        title="Re",
        data_status="real",
        sources=["x"],
        period="p",
        formats=("png",),
    )
    assert not any(text.get_text() == EXAMPLE_WATERMARK for text in fig.texts)


def test_write_produces_csv_and_markdown_for_every_record(tmp_path):
    fig = _figure()
    add_example_watermark(fig)
    manifest = FigureManifest()
    manifest.publish(
        _figure(),
        tmp_path / "one",
        figure_id="one",
        title="One",
        data_status="derived",
        sources=["a.csv", "b.csv"],
        period="train",
        note="caveat",
        formats=("png",),
    )
    csv_path, md_path = manifest.write(tmp_path / "out")
    with csv_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {
            "figure_id": "one",
            "title": "One",
            "data_status": "derived",
            "period": "train",
            "files": "one.png",
            "sources": "a.csv;b.csv",
            "note": "caveat",
        }
    ]
    assert "| one | One | derived | train | a.csv; b.csv | caveat |" in md_path.read_text(
        encoding="utf-8"
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_record_keeps_files_written_by_a_drawing_function(tmp_path):
    fig = _figure()
    add_example_watermark(fig)
    written = save_figure(fig, tmp_path / "drawn", formats=("png",))
    manifest = FigureManifest()
    manifest.record(
        written,
        figure_id="drawn",
        title="Drawn",
        data_status="example",
        sources=["synthetic"],
        period="none",
    )
    assert manifest.records[0].files == ("drawn.png",)
    with pytest.raises(ValueError, match="duplicate figure id"):
        manifest.record(
            written, figure_id="drawn", title="Drawn", data_status="real", sources=["x"], period="p"
        )
