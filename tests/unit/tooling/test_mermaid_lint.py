"""Contracts for the Mermaid lint that guards the published diagrams."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.documentation.mermaid_lint import ROOT, document_errors, lint_block, validate


def test_well_formed_subgraph_flowchart_passes() -> None:
    body = ["flowchart LR", '    subgraph g["Group"]', '        a["A"] --> b["B"]', "    end"]
    assert lint_block(body) == []


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        (["notadiagram", "    a --> b"], "unknown diagram type"),
        (["flowchart LR", '    subgraph g["G"]', "        a --> b"], "1 subgraph but 0 end"),
        (["flowchart LR", '    a["A" --> b'], "unbalanced '['"),
        (["classDiagram", "    class A {", "        +int x"], "unbalanced '{'"),
        (["flowchart LR", '    a["unclosed --> b'], "unmatched double quote"),
        (["sequenceDiagram", "    A->>B: first; then second"], "semicolon ends"),
        ([], "empty diagram"),
    ],
)
def test_lint_reports_each_failure_class(body: list[str], problem: str) -> None:
    assert any(problem in message for message in lint_block(body))


def test_directive_form_is_rejected_because_github_shows_it_as_code(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text("# Page\n\n```{mermaid}\nflowchart LR\n    a --> b\n```\n", encoding="utf-8")
    errors = document_errors(page, tmp_path)
    assert len(errors) == 1
    assert "shown as code on GitHub" in errors[0]


def test_plain_fence_block_is_linted_with_its_line_number(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text("# Page\n\n```mermaid\nnotadiagram\n```\n", encoding="utf-8")
    errors = document_errors(page, tmp_path)
    assert errors == ["page.md:3: mermaid unknown diagram type 'notadiagram'"]


def test_repository_diagrams_are_well_formed() -> None:
    assert validate(ROOT) == []
