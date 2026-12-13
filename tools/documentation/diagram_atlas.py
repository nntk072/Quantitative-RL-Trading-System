#!/usr/bin/env python3
"""Generate the diagram atlas: every Mermaid diagram and published figure, with its page.

The atlas is derived from the pages themselves and from the figure registry, so it lists
exactly the diagrams the site renders. ``--check`` fails when the committed atlas is stale.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tools.documentation.mermaid_lint import blocks

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/architecture/visual_index.md"
REGISTRY = ROOT / "docs/figure_registry.json"
GENERATED_PAGES = frozenset({"docs/reference/generated_views.md"})
EXCLUDED = frozenset({"docs/architecture/visual_index.md"})


@dataclass(frozen=True)
class DiagramEntry:
    """One Mermaid diagram found in a page."""

    page: str
    title: str
    line: int
    kind: str
    generated: bool


def page_title(text: str, fallback: str) -> str:
    """Return the first level-one heading of a page, or the fallback when it has none.

    Args:
        text: Markdown page text.
        fallback: Value returned when the page has no level-one heading.

    Returns:
        Text of the first line that starts with ``# ``, stripped, or ``fallback`` when no such line
        exists.
    """
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def diagram_entries(root: Path = ROOT) -> list[DiagramEntry]:
    """Every Mermaid block in the hand-written docs, in page order.

    Args:
        root: Repository root whose ``docs`` tree is scanned. Defaults to the module's ``ROOT``.

    Returns:
        List of ``DiagramEntry`` records, one per Mermaid block, in sorted page order. Generated API
        pages, build output and excluded pages are skipped.
    """
    entries: list[DiagramEntry] = []
    for path in sorted((root / "docs").rglob("*.md")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("docs/api/", "docs/_build/")) or relative in EXCLUDED:
            continue
        text = path.read_text(encoding="utf-8")
        found = blocks(text)
        if not found:
            continue
        title = page_title(text, path.stem)
        for line, body in found:
            content = [item for item in body if item.strip() and not item.strip().startswith("%%")]
            kind = content[0].strip().split()[0] if content else "empty"
            entries.append(DiagramEntry(relative, title, line, kind, relative in GENERATED_PAGES))
    return entries


def figure_entries(root: Path = ROOT) -> list[dict[str, str]]:
    """Return the registered figures, sorted by id.

    Args:
        root: Repository root containing ``docs/figure_registry.json``.

    Returns:
        Registry entries as dicts, sorted by their ``id`` field.
    """
    data = json.loads((root / "docs/figure_registry.json").read_text(encoding="utf-8"))
    return sorted(data["entries"], key=lambda entry: entry["id"])


def _link(target: str) -> str:
    """Relative link from the atlas page, which lives in docs/architecture/, to a repo path."""
    return os.path.relpath(target, "docs/architecture").replace(os.sep, "/")


def render_atlas(root: Path = ROOT) -> str:
    """Return the atlas page listing each Mermaid diagram and each registered figure.

    Args:
        root: Repository root from which diagrams and figures are read.

    Returns:
        Atlas page as Markdown text, ending with a single newline.
    """
    diagrams = diagram_entries(root)
    figures = figure_entries(root)
    counts = Counter(entry.kind for entry in diagrams)
    lines = [
        "# Diagrams and figures",
        "",
        "Every diagram and published figure on this site, generated from the pages and the "
        "figure registry by `tools/documentation/diagram_atlas.py`. Generated diagrams are "
        "rendered from the code by [generated views](../reference/generated_views.md); the "
        "rest are authored Mermaid or published SVG schematics.",
        "",
        f"There are {len(diagrams)} Mermaid diagrams ({', '.join(f'{count} {kind}' for kind, count in sorted(counts.items()))}) "
        f"and {len(figures)} registered figures.",
        "",
        "## Diagrams",
        "",
        "| Diagram | Type | Source |",
        "|---|---|---|",
    ]
    for entry in diagrams:
        source = "generated" if entry.generated else "authored"
        target = _link(entry.page)
        lines.append(f"| [{entry.title}]({target}) | `{entry.kind}` | {source} |")
    lines += ["", "## Figures", ""]
    for figure in figures:
        asset = figure.get("asset")
        description = figure["description"]
        page = _link(figure["source_page"])
        lines.append(f"### {figure['id']}")
        lines.append("")
        if asset:
            lines.append(f"![{description}]({_link(asset)})")
            lines.append("")
        lines.append(f"{description} Shown on [{figure['source_page'].split('/')[-1]}]({page}).")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None, *, output: Path = OUTPUT, root: Path = ROOT) -> int:
    """Write the atlas (--write) or fail when the committed atlas is stale (--check).

    Args:
        argv: Command-line arguments. ``None`` reads ``sys.argv``. ``--write`` or ``--check`` is
            required.
        output: Atlas page path written by ``--write`` and compared by ``--check``.
        root: Repository root used to render the atlas and its relative paths.

    Returns:
        Process exit status: 0 on success, or 1 when ``--check`` finds the committed atlas is stale.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the atlas page")
    mode.add_argument("--check", action="store_true", help="fail if the atlas is stale")
    args = parser.parse_args(argv)
    content = render_atlas(root)
    if args.write:
        output.write_text(content, encoding="utf-8")
        print(f"Wrote {output.relative_to(root)}.")
        return 0
    current = output.read_text(encoding="utf-8") if output.is_file() else ""
    if current != content:
        print(f"{output.relative_to(root)} is stale; run diagram_atlas --write.")
        return 1
    print("Diagram atlas is current.")
    return 0


__all__ = ["DiagramEntry", "diagram_entries", "figure_entries", "main", "render_atlas"]


if __name__ == "__main__":
    sys.exit(main())
