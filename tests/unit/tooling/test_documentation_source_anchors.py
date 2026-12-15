"""Tests for source-line anchors in documentation pages."""

from __future__ import annotations

from pathlib import Path

from tools.documentation.check_docs import stale_source_anchors

SOURCE = """\
import math


def scale(value):
    result = math.sqrt(value)
    return result
"""


def _tree(root: Path, page: str) -> Path:
    (root / "pkg").mkdir()
    (root / "pkg" / "mod.py").write_text(SOURCE, encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "page.md").write_text(page, encoding="utf-8")
    return root


def test_anchor_inside_named_definition_passes(tmp_path: Path) -> None:
    root = _tree(tmp_path, "| `scale` | [pkg/mod.py:5](../pkg/mod.py#L5) |\n")

    assert stale_source_anchors(root) == []


def test_anchor_on_moved_definition_reports_its_new_line(tmp_path: Path) -> None:
    root = _tree(tmp_path, "[`scale`](../pkg/mod.py#L1)\n")

    failures = stale_source_anchors(root)

    assert len(failures) == 1
    assert "stale source anchor ../pkg/mod.py#L1" in failures[0]
    assert "start at line(s) 4" in failures[0]


def test_row_naming_no_definition_in_the_source_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, "[helper](../pkg/mod.py#L5)\n")

    failures = stale_source_anchors(root)

    assert len(failures) == 1
    assert "is not inside any definition the row names" in failures[0]


def test_anchor_inside_decorator_of_named_test_passes(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(
        '@parametrize(\n    "x",\n    [1, 2],\n)\ndef test_case(x):\n    assert x\n',
        encoding="utf-8",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "page.md").write_text(
        "[test_case](../pkg/mod.py#L3) case\n", encoding="utf-8"
    )

    assert stale_source_anchors(tmp_path) == []


def test_missing_source_file_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, "[scale](../pkg/absent.py#L2)\n")

    failures = stale_source_anchors(root)

    assert len(failures) == 1
    assert "missing source file ../pkg/absent.py" in failures[0]


def test_fenced_code_examples_are_not_checked(tmp_path: Path) -> None:
    root = _tree(tmp_path, "```\n[scale](../pkg/mod.py#L1)\n```\n")

    assert stale_source_anchors(root) == []
