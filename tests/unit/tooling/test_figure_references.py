"""Contracts for finding figure references in documentation pages."""

from __future__ import annotations

from tools.documentation.figures import image_references


def test_markdown_image_and_figure_directive_are_both_references() -> None:
    text = "![Chart](a.svg)\n\n```{figure} b.svg\n:alt: Bar\n:width: 80%\n\nCaption.\n```\n"
    assert image_references(text) == [("Chart", "a.svg"), ("Bar", "b.svg")]


def test_colon_fence_figure_without_alt_text_reports_empty_alt() -> None:
    assert image_references(":::{figure} c.svg\n\nCaption\n:::\n") == [("", "c.svg")]


def test_text_without_images_has_no_references() -> None:
    assert image_references("# Page\n\nPlain prose with `{figure}` mentioned inline.\n") == []
