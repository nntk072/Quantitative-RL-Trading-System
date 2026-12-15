#!/usr/bin/env python3
"""Lint the Mermaid diagrams in the maintained documentation.

Checks the failures that otherwise appear only as a blank figure in the browser: an
unknown diagram type, a ``subgraph`` without its ``end``, brackets that do not close,
and an empty block. It does not render the diagram; that needs a browser.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FENCE_OPEN = re.compile(r"^\s*```(?:\{mermaid\}|mermaid)\s*$")
DIRECTIVE_FENCE = re.compile(r"^\s*```\{mermaid\}\s*$")
FENCE_CLOSE = re.compile(r"^\s*```\s*$")
DIAGRAM_TYPES = frozenset(
    {
        "flowchart",
        "graph",
        "sequenceDiagram",
        "stateDiagram",
        "stateDiagram-v2",
        "classDiagram",
        "erDiagram",
        "mindmap",
        "gitGraph",
        "timeline",
        "gantt",
        "pie",
        "journey",
    }
)
PAIRS = (("[", "]"), ("(", ")"), ("{", "}"))
QUOTED = re.compile(r'"[^"]*"')


def blocks(text: str) -> list[tuple[int, list[str]]]:
    """Return (1-based line of the opening fence, body lines) for each Mermaid block.

    Args:
        text: Markdown source to scan.

    Returns:
        A list with one ``(line, body)`` tuple per Mermaid block, in document order.
        ``line`` is the 1-based number of the opening fence that ``FENCE_OPEN``
        matched, and ``body`` holds the lines between the fences, excluding the
        fences themselves.
    """
    found: list[tuple[int, list[str]]] = []
    current: list[str] | None = None
    start = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if current is None:
            if FENCE_OPEN.match(line):
                current, start = [], number
        elif FENCE_CLOSE.match(line):
            found.append((start, current))
            current = None
        else:
            current.append(line)
    return found


def lint_block(body: list[str]) -> list[str]:
    """Return problems with one Mermaid block; an empty list means it passes.

    Args:
        body: Lines of one Mermaid block, without its fences.

    Returns:
        Human-readable problem strings. Blank lines and ``%%`` comment lines are
        ignored. Problems are an empty diagram, an unknown diagram type, unequal
        ``subgraph`` and ``end`` counts in flowcharts and graphs, unbalanced bracket
        pairs outside quoted labels, an odd number of double quotes, and a semicolon
        in a sequence diagram.
    """
    content = [line for line in body if line.strip() and not line.strip().startswith("%%")]
    if not content:
        return ["empty diagram"]
    problems: list[str] = []
    header = content[0].strip().split()[0]
    if header not in DIAGRAM_TYPES:
        problems.append(f"unknown diagram type '{header}'")
    if header in {"flowchart", "graph"}:
        opened = sum(1 for line in content if re.match(r"^\s*subgraph\b", line))
        closed = sum(1 for line in content if line.strip() == "end")
        if opened != closed:
            problems.append(f"{opened} subgraph but {closed} end")
    text = "\n".join(QUOTED.sub('""', line) for line in content)
    for opening, closing in PAIRS:
        if text.count(opening) != text.count(closing):
            problems.append(f"unbalanced '{opening}' and '{closing}'")
    if sum(line.count('"') for line in content) % 2:
        problems.append("unmatched double quote")
    if header == "sequenceDiagram" and any(";" in QUOTED.sub('""', line) for line in content):
        problems.append("semicolon ends the statement in a sequence diagram; use a comma")
    return problems


def document_errors(path: Path, root: Path = ROOT) -> list[str]:
    """Return ``file:line: problem`` entries for every Mermaid block in one page.

    Both the plain ``mermaid`` fence and the directive form render as diagrams on the site,
    but GitHub renders only the plain fence, so the directive form is rejected.

    Args:
        path: Markdown page to check.
        root: Repository root. Reported paths are relative to it.

    Returns:
        A list of ``file:line: problem`` strings. It has one entry for each
        directive-form fence and one for each problem that ``lint_block`` reports
        for a block, located at the block's opening fence. The list is empty when
        the page passes.
    """
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if DIRECTIVE_FENCE.match(line):
            errors.append(
                f"{path.relative_to(root)}:{number}: mermaid directive form is shown as code on "
                "GitHub; use the plain mermaid fence"
            )
    for start, body in blocks(text):
        for problem in lint_block(body):
            errors.append(f"{path.relative_to(root)}:{start}: mermaid {problem}")
    return errors


def hand_written_pages(root: Path = ROOT) -> list[Path]:
    """Every docs page a reader sees, excluding the generated API tree and build output.

    Args:
        root: Repository root that contains ``docs/``.

    Returns:
        The sorted ``.md`` paths under ``root/docs``, excluding ``docs/api/`` and
        ``docs/_build/``.
    """
    pages = []
    for path in sorted((root / "docs").rglob("*.md")):
        relative = path.relative_to(root).as_posix()
        if not relative.startswith(("docs/api/", "docs/_build/")):
            pages.append(path)
    return pages


def validate(root: Path = ROOT) -> list[str]:
    """Return every Mermaid failure in the hand-written docs.

    Args:
        root: Repository root that contains ``docs/``.

    Returns:
        The ``document_errors`` entries for every hand-written page, in page order.
        The list is empty when all diagrams pass.
    """
    errors: list[str] = []
    for page in hand_written_pages(root):
        errors.extend(document_errors(page, root))
    return errors


def main(argv: list[str] | None = None) -> int:
    """Lint every hand-written docs page and report the diagrams that fail.

    Args:
        argv: Accepted for entry-point compatibility. The value is ignored.

    Returns:
        ``1`` after printing each error when any hand-written page fails, otherwise
        ``0`` after printing the number of blocks checked.
    """
    del argv
    errors = validate(ROOT)
    if errors:
        print("\n".join(errors))
        return 1
    checked = sum(
        len(blocks(page.read_text(encoding="utf-8"))) for page in hand_written_pages(ROOT)
    )
    print(f"Mermaid diagrams are well formed ({checked} blocks checked).")
    return 0


__all__ = ["blocks", "document_errors", "hand_written_pages", "lint_block", "main"]


if __name__ == "__main__":
    sys.exit(main())
