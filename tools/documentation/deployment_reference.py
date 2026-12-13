#!/usr/bin/env python3
"""Generate the deployment reference from entrypoints, packaging, images, and workflows."""

from __future__ import annotations

import argparse
import ast
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/deployment/reference.md"

# Operator commands and the modules whose literal environment reads define them.
# A root wrapper that only forwards to a module lists that module instead.
ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "live_trading_rl.py": ("live_trading_rl.py",),
    "live_trading.py": ("integrations/mt5/cli/multi_symbol_trading.py",),
    "demo_trading.py": ("integrations/mt5/cli/single_symbol_demo.py",),
}

# Variables the deployment procedure documents but no code reads.
CONVENTION_VARIABLES: dict[str, str] = {
    "MODEL_STORE": "shell variable in the promotion procedure; no code reads it",
}

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_IMAGE_STAGE = re.compile(r"^FROM\s+(\S+)(?:\s+AS\s+(\S+))?\s*$", re.IGNORECASE | re.MULTILINE)
_QUALITY_PROFILE = re.compile(r"\./tools/check\s+([a-z]+)")


@dataclass(frozen=True)
class EnvRead:
    """One literal environment read in an entrypoint module."""

    name: str
    default: str
    location: str


@dataclass(frozen=True)
class ImageStage:
    """One named or anonymous stage of the container build."""

    name: str
    base: str
    user: str
    entrypoint: str


@dataclass(frozen=True)
class JobSummary:
    """One workflow job: its runner, the quality profiles it runs, and its image targets."""

    name: str
    runs_on: str
    profiles: tuple[str, ...]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class WorkflowSummary:
    """One GitHub workflow with its trigger labels and jobs."""

    file: str
    name: str
    triggers: tuple[str, ...]
    jobs: tuple[JobSummary, ...]


def env_reads(path: Path, root: Path = ROOT) -> list[EnvRead]:
    """Return every literal environment read in one module, sorted by name.

    Args:
        path: Python module to scan for literal environment reads.
        root: Repository root used to make the recorded location relative. Defaults to ``ROOT``.

    Returns:
        List of ``EnvRead`` records for reads whose variable name matches the environment-name
        pattern, sorted by name and then location. ``default`` is the source text of the default
        argument, or ``"(no default)"`` when none is given or the read is a subscript. ``location``
        is ``"<relative path>:<line number>"``.
    """
    reads: list[EnvRead] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        name: str | None
        if isinstance(node, ast.Call) and _is_env_read(node.func) and node.args:
            name = _literal(node.args[0])
            default = ast.unparse(node.args[1]) if len(node.args) > 1 else "(no default)"
        elif isinstance(node, ast.Subscript) and _is_environ(node.value):
            name = _literal(node.slice)
            default = "(no default)"
        else:
            continue
        if name and _ENV_NAME.match(name):
            location = f"{path.relative_to(root).as_posix()}:{node.lineno}"
            reads.append(EnvRead(name, default, location))
    return sorted(reads, key=lambda read: (read.name, read.location))


def console_scripts(pyproject: Path) -> dict[str, str]:
    """Return the installed console commands and their targets.

    Args:
        pyproject: Path to ``pyproject.toml``. It must contain a ``[project]`` table.

    Returns:
        Dictionary mapping each console command name to its target, sorted by name. Empty when the
        project declares no scripts.
    """
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    return dict(sorted(project.get("scripts", {}).items()))


def image_stages(dockerfile: Path) -> list[ImageStage]:
    """Return each build stage with its base, final user, and entrypoint.

    Args:
        dockerfile: Path to the Dockerfile to parse.

    Returns:
        List of ``ImageStage`` records in file order. ``name`` is the stage alias, or the base image
        when the stage has no alias. ``user`` is the last ``USER`` in the stage, or ``"image
        default"``. ``entrypoint`` is the stage's ``ENTRYPOINT`` text; when there is none it is
        ``"inherited from <base>"`` if the base is an earlier stage, otherwise ``"image default"``.
    """
    text = dockerfile.read_text(encoding="utf-8")
    starts = list(_IMAGE_STAGE.finditer(text))
    stages: list[ImageStage] = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        block = text[match.start() : end]
        base = match.group(1)
        users = re.findall(r"^USER\s+(\S+)\s*$", block, re.MULTILINE)
        entry = re.search(r"^ENTRYPOINT\s+(.+?)\s*$", block, re.MULTILINE)
        earlier = {stage.name for stage in stages}
        if entry:
            entrypoint = entry.group(1)
        elif base in earlier:
            entrypoint = f"inherited from {base}"
        else:
            entrypoint = "image default"
        stages.append(
            ImageStage(
                name=match.group(2) or base,
                base=base,
                user=users[-1] if users else "image default",
                entrypoint=entrypoint,
            )
        )
    return stages


def workflow_summaries(root: Path) -> list[WorkflowSummary]:
    """Return each GitHub workflow's triggers, jobs, quality profiles, and image targets.

    Args:
        root: Repository root. Every ``*.yml`` file under ``.github/workflows`` is read in sorted
            order.

    Returns:
        List of ``WorkflowSummary`` records, one per workflow file, holding its file name, workflow
        name, trigger labels, and job summaries.
    """
    summaries: list[WorkflowSummary] = []
    for path in sorted((root / ".github/workflows").glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        # PyYAML reads the bare key `on` as the boolean True.
        triggers = data.get("on", data.get(True, {}))
        if isinstance(triggers, str):
            triggers = {triggers: None}
        elif isinstance(triggers, list):
            triggers = dict.fromkeys(triggers)
        trigger_labels = tuple(
            _trigger_label(name, spec) for name, spec in sorted(triggers.items())
        )
        jobs = tuple(_job_summary(job_name, job) for job_name, job in data.get("jobs", {}).items())
        summaries.append(
            WorkflowSummary(
                file=path.name,
                name=str(data.get("name", path.stem)),
                triggers=trigger_labels,
                jobs=jobs,
            )
        )
    return summaries


def _job_summary(job_name: str, job: dict[str, Any]) -> JobSummary:
    """Summarize one workflow job's runner, quality profiles, and image targets."""
    steps = job.get("steps", [])
    profiles = dict.fromkeys(
        profile for step in steps for profile in _QUALITY_PROFILE.findall(str(step.get("run", "")))
    )
    targets = tuple(
        str(step.get("with", {}).get("target"))
        for step in steps
        if "build-push-action" in str(step.get("uses", ""))
    )
    return JobSummary(
        name=job_name,
        runs_on=str(job.get("runs-on", "")),
        profiles=tuple(profiles),
        targets=targets,
    )


def _trigger_label(name: object, spec: object) -> str:
    """Name a workflow trigger with its branch or tag filters, when it has any."""
    filters = []
    if isinstance(spec, dict):
        for key, values in sorted(spec.items()):
            if isinstance(values, list):
                filters.append(f"{key} {', '.join(str(value) for value in values)}")
    return f"{name} ({'; '.join(filters)})" if filters else str(name)


def render_deployment_reference(root: Path = ROOT) -> str:
    """Render the deployment reference as Markdown from the repository sources.

    Args:
        root: Repository root that holds the entrypoint modules, ``pyproject.toml``, the Dockerfile,
            and ``.github/workflows``. Defaults to ``ROOT``.

    Returns:
        Markdown text for the deployment reference. It ends with a single newline.

    Raises:
        FileNotFoundError: If an entrypoint module is missing.
    """
    for files in ENTRYPOINTS.values():
        for file in files:
            if not (root / file).is_file():
                raise FileNotFoundError(f"entrypoint module is missing: {file}")

    lines = [
        "# Deployment reference",
        "",
        "<!-- Generated by tools/documentation/deployment_reference.py from the entrypoint",
        "modules, pyproject.toml, the Dockerfile, and GitHub workflows. Do not edit by hand;",
        "run the generator with --write after changing those sources. -->",
        "",
        "This page lists what the repository declares. The deployment section explains",
        "when to use each item. A variable's default is the Python expression the code",
        "uses when the variable is unset.",
        "",
        "## Command entrypoints",
        "",
        "| Command | Implemented in |",
        "|---|---|",
    ]
    for command, files in ENTRYPOINTS.items():
        lines.append(f"| `{command}` | {', '.join(f'`{file}`' for file in files)} |")

    lines += [
        "",
        "## Environment variables read by entrypoints",
        "",
        "| Variable | Command | Default | Read at |",
        "|---|---|---|---|",
    ]
    rows = [
        (read.name, command, read.default, read.location)
        for command, files in ENTRYPOINTS.items()
        for file in files
        for read in env_reads(root / file, root)
    ]
    for name, command, default, location in sorted(rows):
        lines.append(f"| `{name}` | `{command}` | `{_cell(default)}` | `{location}` |")

    lines += [
        "",
        "## Documented convention variables",
        "",
        "Named in the deployment procedure. No code reads these; they are shell conventions.",
        "",
        "| Variable | Meaning |",
        "|---|---|",
    ]
    for name, meaning in sorted(CONVENTION_VARIABLES.items()):
        lines.append(f"| `{name}` | {_cell(meaning)} |")

    lines += ["", "## Console commands", "", "| Command | Target |", "|---|---|"]
    for name, target in console_scripts(root / "pyproject.toml").items():
        lines.append(f"| `{name}` | `{_cell(target)}` |")

    lines += [
        "",
        "## Container image stages",
        "",
        "| Stage | Base | User | Entrypoint |",
        "|---|---|---|---|",
    ]
    for stage in image_stages(root / "Dockerfile"):
        lines.append(
            f"| `{stage.name}` | `{stage.base}` | `{stage.user}` | `{_cell(stage.entrypoint)}` |"
        )

    lines += ["", "## GitHub workflows", ""]
    for workflow in workflow_summaries(root):
        triggers = ", ".join(f"`{trigger}`" for trigger in workflow.triggers)
        lines += [
            f"### {workflow.name} (`{workflow.file}`)",
            "",
            f"Triggers: {triggers}.",
            "",
            "| Job | Runner | Quality profile | Image targets |",
            "|---|---|---|---|",
        ]
        for job in workflow.jobs:
            profiles = ", ".join(f"`{p}`" for p in job.profiles) or "none"
            targets = ", ".join(f"`{t}`" for t in job.targets) or "none"
            lines.append(f"| `{job.name}` | `{job.runs_on}` | {profiles} | {targets} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _is_env_read(func: ast.expr) -> bool:
    """Return whether a call target is os.getenv or os.environ.get."""
    if isinstance(func, ast.Name):
        return func.id == "getenv"
    if isinstance(func, ast.Attribute):
        if func.attr == "getenv":
            return isinstance(func.value, ast.Name) and func.value.id == "os"
        return func.attr == "get" and _is_environ(func.value)
    return False


def _is_environ(node: ast.expr) -> bool:
    """Return whether an expression is os.environ or a bare environ name."""
    if isinstance(node, ast.Name):
        return node.id == "environ"
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _literal(node: ast.expr) -> str | None:
    """Return the string value of a literal node, or None."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _cell(text: str) -> str:
    """Escape a value for a Markdown table cell."""
    return text.replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    """Write the deployment reference, or fail when the committed page is stale.

    Args:
        argv: Command-line arguments to parse. ``None`` reads ``sys.argv[1:]``. ``--write`` writes
            the generated page to its committed location, and ``--check`` fails when that file is
            missing or differs from the generated text. With neither flag the page is printed.

    Returns:
        ``0`` on success, including a successful ``--write`` or a current ``--check``; ``1`` when
        ``--check`` finds a stale or missing page.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="write the generated reference")
    action.add_argument("--check", action="store_true", help="fail if the reference is stale")
    args = parser.parse_args(argv)
    rendered = render_deployment_reference()
    if args.write:
        OUTPUT.write_text(rendered, encoding="utf-8")
        return 0
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != rendered:
            print(f"generated deployment reference is stale: {OUTPUT.relative_to(ROOT)}")
            return 1
        print("Deployment reference matches the entrypoints, packaging, images, and workflows.")
        return 0
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
