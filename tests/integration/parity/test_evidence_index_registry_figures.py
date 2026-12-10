"""Figure export from a canonical registry view: the registry comparison view becomes a figure.

The figure table is built from ``experiments.registry.queries.compare_metrics`` on a registry
published from the synthetic study fixture. Runs without a value stay in the table and are drawn as
placeholders, so the export covers both the plotted and the not-plotted paths on real view rows.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from tools.documentation.evidence_index.model import OutputSpec
from tools.documentation.evidence_index.render import render_files

from artifacts.blobs import BlobStore
from experiments.registry import queries
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.queries import Table
from experiments.registry.records import RegistryLayout
from tests.integration.parity import result_registry_support as support

FIGURE_COLUMNS = ("run", "label", "status", "value", "ci_low", "ci_high")


def _comparison_view(tmp_path: Path) -> Table:
    layout = RegistryLayout(tmp_path / "registry")
    support.publish_study(layout, tmp_path / "work")
    rebuild_registry(layout, BlobStore(layout.blobs))
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        return queries.compare_metrics(con, metric="avg_trade")
    finally:
        con.close()


def _figure_from_view(view: Table) -> Table:
    index = {name: position for position, name in enumerate(view.columns)}
    rows = tuple(
        (
            row[index["run_id"]],
            row[index["arm_label"]],
            row[index["evaluation_status"]] or row[index["engineering_status"]],
            row[index["value"]],
            None,
            None,
        )
        for row in view.rows
    )
    return Table(columns=FIGURE_COLUMNS, rows=rows)


def _figure_spec() -> OutputSpec:
    return OutputSpec(
        output_id="F-avg-trade",
        kind="figure",
        title="Average trade by arm",
        view_id="registry_compare",
        columns=("value",),
        expected_runs=(),
        question_ids=(),
        method_id="M-registry",
    )


def test_figure_export_from_the_registry_comparison_view(tmp_path: Path) -> None:
    view = _comparison_view(tmp_path)
    figure = _figure_from_view(view)

    files = dict(render_files(_figure_spec(), figure))

    assert list(files) == ["figures/F-avg-trade.csv", "figures/F-avg-trade.svg"]
    csv_lines = files["figures/F-avg-trade.csv"].decode("utf-8").splitlines()
    assert csv_lines[0] == ",".join(FIGURE_COLUMNS)
    assert len(csv_lines) == len(view.rows) + 1


def test_figure_states_how_many_view_rows_are_plotted(tmp_path: Path) -> None:
    view = _comparison_view(tmp_path)
    figure = _figure_from_view(view)
    plotted = sum(1 for row in figure.rows if isinstance(row[3], (int, float)))
    absent = len(figure.rows) - plotted

    svg = dict(render_files(_figure_spec(), figure))["figures/F-avg-trade.svg"]

    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert plotted >= 1
    assert absent >= 1, "the failed arm must reach the figure as a placeholder"
    assert f"{plotted} plotted, {absent} not plotted".encode() in svg


def test_figure_bytes_are_stable_for_the_same_registry_view(tmp_path: Path) -> None:
    figure = _figure_from_view(_comparison_view(tmp_path))

    first = dict(render_files(_figure_spec(), figure))
    second = dict(render_files(_figure_spec(), figure))

    assert first == second
    assert b"Date" not in first["figures/F-avg-trade.svg"]
