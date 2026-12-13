#!/usr/bin/env python3
"""Validate figure provenance, source pages, and image alt text."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "docs/figure_registry.json"
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
IMAGE_SUFFIXES = {".png", ".svg", ".jpg", ".jpeg", ".webp", ".gif"}
FIGURE_DIRECTIVE = re.compile(r"^\s*(?:`{3,}|:{3,})\{(?:figure|image)\}\s+(\S+)\s*$")
OPTION = re.compile(r"^\s*:([A-Za-z][\w-]*):\s*(.*?)\s*$")


def image_references(text: str) -> list[tuple[str, str]]:
    """Return (alt text, target) for Markdown images and MyST figure or image directives.

    Args:
        text: Markdown source of one page.

    Returns:
        A list of ``(alt, target)`` pairs. Markdown image links come first, in source
        order. Each ``figure`` or ``image`` directive follows, with its ``:alt:``
        option as ``alt``, or an empty string when the option is absent.
    """
    references = list(IMAGE.findall(text))
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = FIGURE_DIRECTIVE.match(line)
        if not match:
            continue
        alt = ""
        for option_line in lines[index + 1 :]:
            option = OPTION.match(option_line)
            if not option:
                break
            if option.group(1) == "alt":
                alt = option.group(2)
        references.append((alt, match.group(1)))
    return references


def validate() -> list[str]:
    """Return registry, source-page, local-asset, and alt-text failures.

    Returns:
        A list of failure messages, empty when every check passes. The checks cover
        the figure registry (unique IDs, the required ``kind``, ``source_page``,
        ``description``, ``provenance``, and ``rights`` fields, the existence of the
        source page, and that each asset exists and is referenced by its source page
        unless the entry is Mermaid), image references in maintained Markdown (a
        non-empty alt text, paths inside the repository, and existing files), and
        agreement between the image assets the docs use and the assets the registry
        names.
    """
    data: dict[str, Any] = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    errors: list[str] = []
    ids = [str(entry.get("id", "")) for entry in entries]
    if not ids or len(ids) != len(set(ids)) or "" in ids:
        errors.append("figure registry IDs must be present and unique")
    registered_assets: set[str] = set()
    for entry in entries:
        identity = entry.get("id", "<unknown>")
        for required in ("kind", "source_page", "description", "provenance", "rights"):
            if not str(entry.get(required, "")).strip():
                errors.append(f"{identity}: missing {required}")
        source = ROOT / str(entry.get("source_page", ""))
        if not source.is_file():
            errors.append(f"{identity}: missing source page {entry.get('source_page')}")
        asset = entry.get("asset")
        if asset:
            relative = str(asset)
            registered_assets.add(relative)
            if not (ROOT / relative).is_file():
                errors.append(f"{identity}: missing asset {relative}")
            elif os.path.relpath(ROOT / relative, start=source.parent) not in source.read_text(
                encoding="utf-8"
            ):
                errors.append(f"{identity}: source page does not reference {relative}")
        elif entry.get("kind") != "mermaid":
            errors.append(f"{identity}: non-Mermaid entry must name its asset")

    found_assets: set[str] = set()
    for page in (ROOT / "docs").rglob("*.md"):
        if "_build" in page.parts:
            continue
        for alt_text, target in image_references(page.read_text(encoding="utf-8")):
            if not alt_text.strip():
                errors.append(f"{page.relative_to(ROOT)}: image has empty alt text: {target}")
            if Path(target.split("#", maxsplit=1)[0]).suffix.lower() in IMAGE_SUFFIXES:
                image_path = (page.parent / target.split("#", maxsplit=1)[0]).resolve()
                try:
                    relative = image_path.relative_to(ROOT).as_posix()
                except ValueError:
                    errors.append(f"{page.relative_to(ROOT)}: image escapes repository: {target}")
                    continue
                found_assets.add(relative)
                if not image_path.is_file():
                    errors.append(f"{page.relative_to(ROOT)}: missing image asset: {target}")
    for asset in sorted(found_assets - registered_assets):
        errors.append(f"image asset is missing from docs/figure_registry.json: {asset}")
    for asset in sorted(registered_assets - found_assets):
        errors.append(f"registered image is not referenced by maintained Markdown: {asset}")
    return errors


def main() -> int:
    """Print the figure audit result and return a CI-friendly status.

    Returns:
        ``1`` after printing each failure from ``validate`` when any check fails, and
        ``0`` after printing the number of registered figures otherwise.
    """
    errors = validate()
    if errors:
        print("Figure checks failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    print(f"Figure registry is valid ({len(data['entries'])} figures, no orphan image assets).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
