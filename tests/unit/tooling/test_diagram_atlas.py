"""Contracts for the diagram atlas: every diagram and figure, with its page."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.documentation import diagram_atlas as atlas


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small docs tree; figure registry access is replaced so no JSON is read."""
    (tmp_path / "docs" / "concepts").mkdir(parents=True)
    (tmp_path / "docs" / "reference").mkdir()
    (tmp_path / "docs" / "concepts" / "flow.md").write_text(
        "# Flow\n\n```mermaid\nflowchart LR\n    a --> b\n```\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "reference" / "generated_views.md").write_text(
        "# Generated views\n\n```mermaid\nmindmap\n  root((x))\n```\n", encoding="utf-8"
    )
    monkeypatch.setattr(atlas, "figure_entries", lambda root=None: [])
    return tmp_path


def test_atlas_lists_each_directive_diagram_with_its_type(site: Path) -> None:
    entries = {(entry.page, entry.kind) for entry in atlas.diagram_entries(site)}
    assert ("docs/concepts/flow.md", "flowchart") in entries
    assert ("docs/reference/generated_views.md", "mindmap") in entries


def test_atlas_marks_only_the_generated_page_as_generated(site: Path) -> None:
    generated = {entry.page: entry.generated for entry in atlas.diagram_entries(site)}
    assert generated == {
        "docs/concepts/flow.md": False,
        "docs/reference/generated_views.md": True,
    }


def test_atlas_figure_section_embeds_the_image_with_its_description(
    site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figure = {
        "id": "demo",
        "kind": "image",
        "asset": "docs/_static/figures/demo.svg",
        "source_page": "docs/concepts/flow.md",
        "description": "Demo caption.",
    }
    monkeypatch.setattr(atlas, "figure_entries", lambda root=None: [figure])
    text = atlas.render_atlas(site)
    assert "![Demo caption.](../_static/figures/demo.svg)" in text
    assert "Shown on [flow.md](../concepts/flow.md)." in text
