#!/usr/bin/env python3
"""Render reference diagrams from the repository's own declarations.

Each view reads a source of truth and emits Mermaid: the installed command surface
(pyproject.toml and the deployment entrypoints), the top-level configuration sections
(config/base/default.yaml), and the contract dataclasses under decisioning/. The output
page is committed, and ``--check`` fails when it no longer matches the code, so these
diagrams cannot drift from what the package declares.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from tools.documentation.deployment_reference import ENTRYPOINTS, console_scripts

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/reference/generated_views.md"
CONTRACT_MODULES: tuple[str, ...] = (
    "decisioning/actions.py",
    "decisioning/contracts.py",
    "decisioning/observations.py",
    "decisioning/trade_setup.py",
)


@dataclass(frozen=True)
class ContractClass:
    """One dataclass: its name, module, and (field name, annotation) pairs."""

    name: str
    module: str
    fields: tuple[tuple[str, str], ...]


def _node_id(text: str) -> str:
    """Return a Mermaid-safe node id built from word characters."""
    return re.sub(r"\W", "_", text).strip("_")


def command_surface(pyproject: Path, root: Path = ROOT) -> str:
    """Flowchart from each installed command and each entrypoint script to the code it runs.

    Args:
        pyproject: ``pyproject.toml`` whose console scripts are listed.
        root: Repository root. Defaults to the module ``ROOT``.

    Returns:
        Mermaid ``flowchart LR`` source text with one node per installed command, one per
        repository entrypoint, and one per target module they run, joined by arrows.
    """
    lines = ["flowchart LR", '    subgraph installed["Installed commands"]']
    scripts = console_scripts(pyproject)
    for command in scripts:
        lines.append(f'        cmd_{_node_id(command)}["{command}"]')
    lines.append("    end")
    lines.append('    subgraph entry["Repository entrypoints"]')
    for script in ENTRYPOINTS:
        lines.append(f'        script_{_node_id(script)}["{script}"]')
    lines.append("    end")
    lines.append('    subgraph code["Code they run"]')
    targets = sorted(
        {target for target in scripts.values()} | {t for ts in ENTRYPOINTS.values() for t in ts}
    )
    for target in targets:
        lines.append(f'        target_{_node_id(target)}["{target}"]')
    lines.append("    end")
    for command, target in scripts.items():
        lines.append(f"    cmd_{_node_id(command)} --> target_{_node_id(target)}")
    for script, paths in ENTRYPOINTS.items():
        for path in paths:
            lines.append(f"    script_{_node_id(script)} --> target_{_node_id(path)}")
    return "\n".join(lines)


def _leaf_count(value: Any) -> int:
    """Count the leaf keys under a configuration value; an empty mapping or list counts as one."""
    if isinstance(value, dict):
        return sum(_leaf_count(child) for child in value.values()) if value else 1
    if isinstance(value, list):
        return sum(_leaf_count(child) for child in value) if value else 1
    return 1


def configuration_mindmap(default: Path) -> str:
    """Mindmap of the top-level configuration sections with their leaf-key counts.

    Args:
        default: YAML configuration file whose top-level mapping gives the sections, such
            as ``config/base/default.yaml``.

    Returns:
        Mermaid ``mindmap`` source text with one node per top-level section, labelled with
        its leaf-key count.
    """
    data = yaml.safe_load(default.read_text(encoding="utf-8"))
    lines = ["mindmap", "  root((default.yaml))"]
    for section, value in data.items():
        count = _leaf_count(value)
        noun = "key" if count == 1 else "keys"
        lines.append(f"    {section}, {count} {noun}")
    return "\n".join(lines)


def _is_dataclass_decorator(decorator: ast.expr) -> bool:
    """Return True for ``dataclass`` or ``dataclasses.dataclass``, with or without arguments."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id == "dataclass"
    return isinstance(target, ast.Attribute) and target.attr == "dataclass"


def contract_classes(paths: Sequence[Path], root: Path = ROOT) -> list[ContractClass]:
    """Every dataclass declared at module level in the given files, in file order.

    Args:
        paths: Python source files to parse. Each file is read as text and parsed with
            ``ast``; nothing is imported.
        root: Repository root. Each class's module name is its file path relative to this
            root, in POSIX form.

    Returns:
        List of ``ContractClass`` values, one per module-level dataclass, in the order the
        files and their class definitions appear. Each carries the class name, module name,
        and ``(field_name, annotation)`` pairs for its annotated fields. ``ClassVar``
        fields are excluded.
    """
    classes: list[ContractClass] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module = path.relative_to(root).as_posix()
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if not any(_is_dataclass_decorator(decorator) for decorator in node.decorator_list):
                continue
            fields = []
            for statement in node.body:
                if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                    annotation = ast.unparse(statement.annotation)
                    if annotation.startswith("ClassVar"):
                        continue
                    fields.append((statement.target.id, annotation))
            classes.append(ContractClass(node.name, module, tuple(fields)))
    return classes


def _mermaid_type(annotation: str) -> str:
    """Express a Python annotation in Mermaid class syntax (generics use tildes)."""
    text = annotation.strip("\"'")
    text = text.replace("|", " or ").replace("[", "~").replace("]", "~")
    return re.sub(r"\s+", " ", text).strip()


def contract_class_diagram(classes: Sequence[ContractClass]) -> str:
    """Class diagram of the contract dataclasses, with an association where one field names another.

    Args:
        classes: Contract dataclasses as returned by ``contract_classes``.

    Returns:
        Mermaid ``classDiagram`` source text. It has one class block per contract with its
        fields, plus an arrow from a contract to another contract whenever one of its field
        annotations names the other as a whole word.
    """
    names = {contract.name for contract in classes}
    lines = ["classDiagram"]
    for contract in classes:
        lines.append(f"    class {contract.name} {{")
        for field, annotation in contract.fields:
            lines.append(f"        +{_mermaid_type(annotation)} {field}")
        lines.append("    }")
    for contract in classes:
        for field, annotation in contract.fields:
            for target in sorted(names):
                if target != contract.name and re.search(rf"\b{re.escape(target)}\b", annotation):
                    lines.append(f"    {contract.name} --> {target} : {field}")
    return "\n".join(lines)


def render_generated_views(root: Path = ROOT) -> str:
    """Return the full generated reference page.

    Args:
        root: Repository root. The contract modules, ``pyproject.toml``, and
            ``config/base/default.yaml`` are read relative to it.

    Returns:
        Markdown text for the generated views page. It has three sections, each holding a
        Mermaid block: the command surface, the configuration sections, and the contract
        model.
    """
    classes = contract_classes([root / path for path in CONTRACT_MODULES], root)
    parts = [
        "# Generated views",
        "",
        "These diagrams are rendered from the repository's declarations by "
        "`tools/documentation/code_diagrams.py`. They are regenerated, not drawn by hand, so "
        "`tools/check docs` fails when they stop matching the code.",
        "",
        "## Command surface",
        "",
        "Installed commands from `pyproject.toml`, the repository entrypoints the deployment "
        "procedure uses, and the module each one runs.",
        "",
        "```mermaid",
        command_surface(root / "pyproject.toml", root),
        "```",
        "",
        "## Configuration sections",
        "",
        "The top-level sections of `config/base/default.yaml`, the single source of runtime "
        "settings, with the number of leaf keys under each. The [configuration reference]"
        "(configuration.md) lists every key.",
        "",
        "```mermaid",
        configuration_mindmap(root / "config/base/default.yaml"),
        "```",
        "",
        "## Contract model",
        "",
        "Dataclasses that define the observation, action, and trade-setup contracts. An arrow "
        "means one contract holds another as a field. The [action schemas](action_schemas.md) "
        "and [observation schemas](observation_schemas.md) pages give the serialized meaning.",
        "",
        "```mermaid",
        contract_class_diagram(classes),
        "```",
        "",
    ]
    return "\n".join(parts)


def main(argv: list[str] | None = None, *, output: Path = OUTPUT, root: Path = ROOT) -> int:
    """Write the generated page (--write) or fail when it differs from the code (--check).

    Args:
        argv: Command-line arguments without the program name. ``None`` reads
            ``sys.argv``. Exactly one of ``--write`` or ``--check`` is required.
        output: Generated page path that is written or compared.
        root: Repository root used to render the page and to report relative paths.

    Returns:
        ``0`` after writing the page, or when the committed page already matches the code.
        ``1`` in ``--check`` mode when the committed page is missing or differs from the
        rendered text.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the generated page")
    mode.add_argument("--check", action="store_true", help="fail if the committed page is stale")
    args = parser.parse_args(argv)
    content = render_generated_views(root)
    if args.write:
        output.write_text(content, encoding="utf-8")
        print(f"Wrote {output.relative_to(root)}.")
        return 0
    current = output.read_text(encoding="utf-8") if output.is_file() else ""
    if current != content:
        print(f"{output.relative_to(root)} is stale; run code_diagrams --write.")
        return 1
    print("Generated diagram views are current.")
    return 0


__all__ = [
    "CONTRACT_MODULES",
    "ContractClass",
    "command_surface",
    "configuration_mindmap",
    "contract_class_diagram",
    "contract_classes",
    "main",
    "render_generated_views",
]


if __name__ == "__main__":
    sys.exit(main())
