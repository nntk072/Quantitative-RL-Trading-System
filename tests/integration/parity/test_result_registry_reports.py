"""Regenerated CSV, JSON and Markdown registry reports equal the outputs recorded before the change."""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry import cli, queries, reports
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryLayout
from tests.integration.parity import result_registry_support as support

GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "result_registry_reports"
COMMAND_OF = {
    "compare": ["compare"],
    "incomplete": ["incomplete"],
    "resources": ["resources"],
    "status": ["status"],
}


@pytest.fixture
def published(tmp_path: Path) -> RegistryLayout:
    layout = RegistryLayout(tmp_path / "registry")
    support.publish_study(layout, tmp_path / "work")
    rebuild_registry(layout, BlobStore(layout.blobs))
    return layout


def test_regenerated_reports_match_the_outputs_recorded_before_the_change(
    published: RegistryLayout, tmp_path: Path
) -> None:
    blobs = BlobStore(published.blobs)
    con = open_registry(published, blobs)
    try:
        written = reports.write_reports(con, tmp_path / "reports")
    finally:
        con.close()
    expected_names = {f"{name}.{fmt}" for name in reports.REPORT_NAMES for fmt in queries.FORMATS}
    assert {path.name for path in written} == expected_names
    for path in written:
        assert path.read_bytes() == (GOLDEN / path.name).read_bytes(), path.name


def test_report_files_are_the_text_the_command_line_prints(
    published: RegistryLayout, tmp_path: Path
) -> None:
    blobs = BlobStore(published.blobs)
    con = open_registry(published, blobs)
    try:
        written = {path.name: path for path in reports.write_reports(con, tmp_path / "reports")}
    finally:
        con.close()
    for name, command in COMMAND_OF.items():
        for fmt in queries.FORMATS:
            printed = cli.run(["--root", str(published.root), *command, "--format", fmt])
            assert written[f"{name}.{fmt}"].read_bytes() == printed.encode("utf-8"), (name, fmt)


def test_report_command_writes_the_same_files_as_the_library(
    published: RegistryLayout, tmp_path: Path
) -> None:
    out = tmp_path / "cli_reports"
    listing = cli.run(["--root", str(published.root), "report", "--out", str(out)])
    listed = [Path(line) for line in listing.splitlines()]
    assert len(listed) == len(reports.REPORT_NAMES) * len(queries.FORMATS)
    for path in listed:
        assert path.parent == out
        assert path.read_bytes() == (GOLDEN / path.name).read_bytes(), path.name


def test_an_unknown_format_writes_no_report(published: RegistryLayout, tmp_path: Path) -> None:
    blobs = BlobStore(published.blobs)
    con = open_registry(published, blobs)
    try:
        with pytest.raises(ValueError, match="unknown format"):
            reports.write_reports(con, tmp_path / "reports", formats=("xlsx",))
    finally:
        con.close()
    assert not (tmp_path / "reports").exists()


def test_an_unknown_report_name_is_refused(published: RegistryLayout) -> None:
    con = open_registry(published, BlobStore(published.blobs))
    try:
        with pytest.raises(ValueError, match="unknown report"):
            reports.render_report(con, "unknown", "csv")
    finally:
        con.close()
