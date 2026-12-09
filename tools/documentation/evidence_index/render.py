"""Render tables, figures and the static Markdown report of the evidence index.

Every output is rendered from the same ``Table`` that the registry query layer
renders to CSV and Markdown, so no file is maintained by hand. Figures are SVG with a
fixed hash salt and no creation date, so the same table gives the same bytes.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Final

import matplotlib
from matplotlib.figure import Figure

from experiments.registry.queries import Table, render

from .model import (
    CLAIM_SUPPORTED,
    CLAIM_UNSUPPORTED,
    LABELS,
    PLACEHOLDER,
    BuiltOutput,
    EvidenceIndex,
    OutputSpec,
)

SVG_HASH_SALT: Final = "qrl-evidence-index-v1"

LABEL_COLORS: Final[dict[str, str]] = {
    "benchmark": "#4c78a8",
    "pilot": "#f58518",
    "full_scientific_run": "#54a24b",
    "invalid": "#e45756",
    "incomplete": "#9d9d9d",
}


def render_files(spec: OutputSpec, table: Table) -> tuple[tuple[str, bytes], ...]:
    """Render the files of one output from its table.

    Args:
        spec: Output request.
        table: Table built from the canonical view.

    Returns:
        Relative path and bytes of each file.
    """
    csv_bytes = render(table, "csv").encode("utf-8")
    if spec.kind == "table":
        return (
            (f"tables/{spec.output_id}.csv", csv_bytes),
            (f"tables/{spec.output_id}.md", render(table, "md").encode("utf-8")),
        )
    return (
        (f"figures/{spec.output_id}.csv", csv_bytes),
        (f"figures/{spec.output_id}.svg", render_figure(spec, table)),
    )


def render_figure(spec: OutputSpec, table: Table) -> bytes:
    """Draw one interval plot from a figure table, with absent runs marked as placeholders.

    The SVG hash salt and the omitted creation date keep the bytes stable for the
    same table.

    Args:
        spec: Figure request, with its value column first.
        table: Figure table with run, label, status and value columns.

    Returns:
        SVG document bytes.
    """
    value_name = spec.columns[0]
    plotted = 0
    height = 0.42 * max(len(table.rows), 1) + 1.1
    with matplotlib.rc_context({"svg.hashsalt": SVG_HASH_SALT, "svg.fonttype": "none"}):
        figure = Figure(figsize=(7.0, height), dpi=100)
        axes = figure.add_subplot()
        ticks: list[int] = []
        labels: list[str] = []
        for position, row in enumerate(table.rows):
            y = len(table.rows) - 1 - position
            ticks.append(y)
            labels.append(f"{row[0]} [{row[1]}]")
            value = row[3]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                axes.text(0.0, y, PLACEHOLDER, va="center", ha="left", color="#777777")
                continue
            plotted += 1
            color = LABEL_COLORS.get(str(row[1]), "#333333")
            xerr = None
            if (
                len(row) == 6
                and isinstance(row[4], (int, float))
                and isinstance(row[5], (int, float))
            ):
                xerr = [[float(value) - float(row[4])], [float(row[5]) - float(value)]]
            axes.errorbar([float(value)], [y], xerr=xerr, fmt="o", color=color, capsize=3)
        axes.set_yticks(ticks, labels=labels)
        axes.axvline(0.0, color="#bbbbbb", linewidth=0.8)
        axes.set_xlabel(value_name)
        axes.set_title(f"{spec.title}: {plotted} plotted, {len(table.rows) - plotted} not plotted")
        buffer = svg_buffer(figure)
    return buffer


def svg_buffer(figure: Figure) -> bytes:
    """Serialize a figure to SVG bytes with no creation date.

    Args:
        figure: Figure to serialize.

    Returns:
        SVG document bytes.
    """
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue()


def render_report(index: EvidenceIndex, built: Sequence[BuiltOutput]) -> bytes:
    """Render the static Markdown report from the validated index and its outputs.

    Args:
        index: Complete index.
        built: Generated outputs with their tables.

    Returns:
        UTF-8 Markdown bytes.
    """
    lines: list[str] = ["# Evidence index report", ""]
    lines.append(f"Manifest SHA-256: `{index.manifest_sha256}`")
    lines.append("")
    if index.protocol is not None:
        window = index.protocol["exposed_report_only"]
        lines.append(
            f"Protocol: `{index.protocol['path']}` (SHA-256 `{index.protocol['sha256']}`). "
            f"Exposed report window {window['start']} to {window['end_inclusive']}: "
            "boundaries only, no data read, excluded from selection."
        )
        lines.append("")
    lines += ["## Status", "", "| Label | Runs |", "| --- | --- |"]
    for label in LABELS:
        count = sum(1 for run in index.runs if run.label == label)
        lines.append(f"| {label} | {count} |")
    lines += ["", "| Claim status | Claims |", "| --- | --- |"]
    for status in (CLAIM_SUPPORTED, CLAIM_UNSUPPORTED):
        count = sum(1 for claim in index.claims if claim.status == status)
        lines.append(f"| {status} | {count} |")
    lines += ["", "## Questions", "", "| Question | Status | Text |", "| --- | --- | --- |"]
    question_status = index.question_status()
    for question in index.questions:
        lines.append(
            f"| {question.question_id} | {question_status[question.question_id]} | "
            f"{question.text.replace('|', chr(92) + '|')} |"
        )
    lines += ["", "## Claims", ""]
    for claim in index.claims:
        if claim.status == CLAIM_SUPPORTED and claim.text is not None:
            lines.append(f"- {claim.claim_id} ({claim.question_id}), supported: {claim.text}")
        else:
            lines.append(
                f"- {claim.claim_id} ({claim.question_id}), {claim.status}: "
                f"text withheld; {claim.reason}"
            )
    if not index.claims:
        lines.append("No claims are registered.")
    lines += [
        "",
        "## Runs",
        "",
        "| Run | Label | Purpose | Engineering | Outcome |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run in index.runs:
        lines.append(
            f"| {run.run_id} | {run.label} | {run.purpose} | {run.engineering_status} | "
            f"{run.scientific_outcome} |"
        )
    lines += ["", "## Tables", ""]
    for item in built:
        if item.record.kind != "table":
            continue
        lines += output_section(item)
        markdown = dict(item.files)[f"tables/{item.record.output_id}.md"].decode("utf-8")
        lines += [markdown, ""]
    lines += ["## Figures", ""]
    for item in built:
        if item.record.kind != "figure":
            continue
        lines += output_section(item)
        lines += [f"![{item.record.title}](figures/{item.record.output_id}.svg)", ""]
    lines += ["## Sources", "", "| Source | Kind | Path | SHA-256 |", "| --- | --- | --- | --- |"]
    for source in index.sources:
        lines.append(f"| {source.source_id} | {source.kind} | {source.path} | `{source.sha256}` |")
    lines += ["", "## Checks", ""]
    lines += [f"- {name}: {outcome}" for name, outcome in sorted(index.checks.items())]
    return ("\n".join(lines) + "\n").encode("utf-8")


def output_section(item: BuiltOutput) -> list[str]:
    """Return the provenance lines that precede one output in the report.

    Args:
        item: Generated output.

    Returns:
        Markdown lines.
    """
    record = item.record
    files = ", ".join(f"`{path}` `{digest}`" for path, digest in record.files)
    return [
        f"### {record.title} ({record.output_id})",
        "",
        f"Source SHA-256: `{record.source_sha256}`. Rows reported {record.reported_rows}, "
        f"missing value {record.missing_value_rows}, withheld {record.withheld_rows}, "
        f"not_available {record.placeholder_rows}.",
        "",
        f"Regeneration: `{record.regeneration_command}`",
        "",
        f"Files: {files}",
        "",
    ]
