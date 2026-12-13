"""Export tests for the evidence-index render module: CSV, Markdown and SVG figure paths.

Synthetic tables only. The render module has no LaTeX output; these tests cover the
output paths that exist.
"""

from __future__ import annotations

from typing import Any

from tools.documentation.evidence_index.model import PLACEHOLDER, OutputSpec
from tools.documentation.evidence_index.render import (
    LABEL_COLORS,
    render_figure,
    render_files,
)

from experiments.registry.queries import Table


def _table_spec() -> OutputSpec:
    return OutputSpec(
        output_id="T1",
        kind="table",
        title="Synthetic table",
        view_id="V1",
        columns=("value",),
        expected_runs=(),
        question_ids=(),
        method_id="M1",
    )


def _figure_spec() -> OutputSpec:
    return OutputSpec(
        output_id="F1",
        kind="figure",
        title="Synthetic value",
        view_id="V1",
        columns=("value",),
        expected_runs=(),
        question_ids=(),
        method_id="M1",
    )


def _figure_table(*rows: tuple[Any, ...]) -> Table:
    return Table(columns=("run", "label", "status", "value", "ci_low", "ci_high"), rows=rows)


def test_table_output_writes_csv_and_markdown_with_escaped_cells() -> None:
    table = Table(columns=("run_id", "value"), rows=(("r|1", 1.5), ("r2", None)))

    files = dict(render_files(_table_spec(), table))

    assert list(files) == ["tables/T1.csv", "tables/T1.md"]
    assert files["tables/T1.csv"].decode("utf-8") == "run_id,value\nr|1,1.5\nr2,\n"
    markdown = files["tables/T1.md"].decode("utf-8").splitlines()
    assert markdown[0] == "| run_id | value |"
    assert markdown[1] == "| --- | --- |"
    assert markdown[2] == "| r\\|1 | 1.5 |"
    assert markdown[3] == "| r2 |  |"


def test_figure_output_writes_its_csv_and_svg_under_figures() -> None:
    table = _figure_table(("run-a", "benchmark", "valid", 1.0, 0.5, 1.5))

    files = dict(render_files(_figure_spec(), table))

    assert list(files) == ["figures/F1.csv", "figures/F1.svg"]
    assert files["figures/F1.csv"].decode("utf-8").startswith("run,label,status,value")
    assert files["figures/F1.svg"].startswith(b"<?xml")
    assert b"<svg" in files["figures/F1.svg"]


def test_figure_bytes_are_stable_for_the_same_table_and_carry_no_creation_date() -> None:
    table = _figure_table(("run-a", "benchmark", "valid", 1.0, 0.5, 1.5))

    first = render_figure(_figure_spec(), table)
    second = render_figure(_figure_spec(), table)

    assert first == second
    assert b"<dc:date>" not in first


def test_figure_marks_absent_values_as_placeholders_and_counts_them() -> None:
    table = _figure_table(
        ("run-a", "benchmark", "valid", 1.0, None, None),
        ("run-b", "pilot", "missing", None, None, None),
    )

    svg = render_figure(_figure_spec(), table).decode("utf-8")

    assert PLACEHOLDER in svg
    assert "Synthetic value: 1 plotted, 1 not plotted" in svg


def test_figure_colours_each_point_by_its_run_label() -> None:
    table = _figure_table(("run-x", "invalid", "invalid", 0.2, None, None))

    svg = render_figure(_figure_spec(), table).decode("utf-8")

    assert LABEL_COLORS["invalid"].lower() in svg.lower()


def test_interval_figure_with_one_missing_bound_still_draws_the_point() -> None:
    table = _figure_table(("run-a", "full_scientific_run", "valid", 2.0, 1.0, None))

    svg = render_figure(_figure_spec(), table).decode("utf-8")

    assert "Synthetic value: 1 plotted, 0 not plotted" in svg
