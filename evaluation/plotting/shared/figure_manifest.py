"""Provenance manifest for a figure set: data status, period, sources, and example watermarks."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from matplotlib.figure import Figure

from evaluation.plotting.shared.figure_output import (
    FORMATS,
    OKABE_ITO,
    WATERMARK_SIZE,
    save_figure,
    thesis_style,
)

DataStatus = Literal["real", "derived", "schematic", "example"]
EXAMPLE_WATERMARK = "EXAMPLE DATA: synthetic, not a result"
_STATUSES: frozenset[str] = frozenset(get_args(DataStatus))
_COLUMNS = ("figure_id", "title", "data_status", "period", "files", "sources", "note")


@dataclass(frozen=True)
class FigureRecord:
    """One published figure and the evidence it was drawn from."""

    figure_id: str
    title: str
    data_status: str
    period: str
    sources: tuple[str, ...]
    note: str
    files: tuple[str, ...]


@thesis_style
def add_example_watermark(fig: Figure) -> None:
    """Stamp a faint example-data warning diagonally across the figure body.

    Args:
        fig: Figure to stamp.
    """
    fig.text(
        0.5,
        0.5,
        EXAMPLE_WATERMARK,
        ha="center",
        va="center",
        rotation=30,
        color=OKABE_ITO[3],
        alpha=0.22,
        fontsize=WATERMARK_SIZE,
        fontweight="bold",
    )


class FigureManifest:
    """Records figures as they are published and writes the set's manifest."""

    def __init__(self) -> None:
        """Start an empty manifest."""
        self._records: list[FigureRecord] = []

    @property
    def records(self) -> tuple[FigureRecord, ...]:
        """Published figure records in publication order.

        Returns:
            Every record published or recorded so far.
        """
        return tuple(self._records)

    def publish(
        self,
        fig: Figure,
        out_stem: Path | str,
        *,
        figure_id: str,
        title: str,
        data_status: DataStatus,
        sources: Sequence[str],
        period: str,
        note: str = "",
        formats: Sequence[str] = FORMATS,
        dpi: int = 150,
    ) -> list[Path]:
        """Save ``fig`` in each format and record its provenance.

        Example figures get the example-data watermark before they are saved.

        Args:
            fig: Figure to save; it is closed after saving.
            out_stem: Output path without a suffix.
            figure_id: Unique identifier within the set.
            title: Human-readable title.
            data_status: ``real``, ``derived``, ``schematic``, or ``example``.
            sources: Repository or run paths the figure was drawn from.
            period: Data period the figure describes.
            note: Caveats a reader needs.
            formats: Output formats.
            dpi: Raster resolution.

        Returns:
            Paths of the written files.

        Raises:
            ValueError: If the status is unknown, no source is given, or the id repeats.
        """
        self._check(figure_id, data_status, sources)
        if data_status == "example":
            add_example_watermark(fig)
        paths = save_figure(fig, out_stem, formats=tuple(formats), dpi=dpi)
        self._append(figure_id, title, data_status, sources, period, note, paths)
        return paths

    def record(
        self,
        paths: Sequence[Path],
        *,
        figure_id: str,
        title: str,
        data_status: DataStatus,
        sources: Sequence[str],
        period: str,
        note: str = "",
    ) -> None:
        """Record a figure that its drawing function already saved to ``paths``.

        Use this for functions that write their own files. The status, sources and id are checked the same way as ``publish``; the example watermark must already be on the figure.

        Args:
            paths: Files the drawing function wrote.
            figure_id: Unique id, used in the manifest and the file names.
            title: Figure title shown in the review set.
            data_status: One of real, derived, schematic or example.
            sources: Evidence paths the figure was drawn from; at least one is required.
            period: Data period the figure covers, as a label.
            note: Optional caveat printed with the figure.

        Raises:
            ValueError: If the status is unknown, no source is given, or the id repeats.
        """
        self._check(figure_id, data_status, sources)
        self._append(figure_id, title, data_status, sources, period, note, paths)

    def _check(self, figure_id: str, data_status: str, sources: Sequence[str]) -> None:
        """Reject an unknown data status, a missing source, or a repeated figure id.

        Args:
            figure_id: Id of the figure being recorded.
            data_status: Data status to validate.
            sources: Evidence paths to validate.

        Raises:
            ValueError: If any of the three checks fails.
        """
        if data_status not in _STATUSES:
            raise ValueError(f"unknown data status {data_status!r}")
        if not sources:
            raise ValueError(f"{figure_id}: at least one source is required")
        if any(record.figure_id == figure_id for record in self._records):
            raise ValueError(f"duplicate figure id {figure_id!r}")

    def _append(
        self,
        figure_id: str,
        title: str,
        data_status: str,
        sources: Sequence[str],
        period: str,
        note: str,
        paths: Sequence[Path],
    ) -> None:
        """Store one figure record, keeping only the file names of the written paths.

        Args:
            figure_id: Id of the figure.
            title: Figure title.
            data_status: Data status.
            sources: Evidence paths.
            period: Data period label.
            note: Optional caveat.
            paths: Written file paths.
        """
        self._records.append(
            FigureRecord(
                figure_id=figure_id,
                title=title,
                data_status=data_status,
                period=period,
                sources=tuple(sources),
                note=note,
                files=tuple(Path(path).name for path in paths),
            )
        )

    def write(self, out_dir: Path | str) -> tuple[Path, Path]:
        """Write ``manifest.csv`` and ``MANIFEST.md`` for every recorded figure.

        Args:
            out_dir: Directory that receives both files.

        Returns:
            The CSV path and the Markdown path.
        """
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / "manifest.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(_COLUMNS)
            for record in self._records:
                writer.writerow(
                    [
                        record.figure_id,
                        record.title,
                        record.data_status,
                        record.period,
                        ";".join(record.files),
                        ";".join(record.sources),
                        record.note,
                    ]
                )
        lines = [
            "# Figure set",
            "",
            "| id | title | data | period | sources | note |",
            "|---|---|---|---|---|---|",
        ]
        for record in self._records:
            sources = "; ".join(record.sources)
            lines.append(
                f"| {record.figure_id} | {record.title} | {record.data_status} | "
                f"{record.period} | {sources} | {record.note} |"
            )
        md_path = directory / "MANIFEST.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return csv_path, md_path
