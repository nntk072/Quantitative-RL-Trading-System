#!/usr/bin/env python3
"""Check maintained documentation links and package-local guide coverage."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tools.documentation.mermaid_lint import validate as validate_mermaid

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = (
    "configuration",
    "artifacts",
    "market_data",
    "features",
    "trading",
    "decisioning",
    "simulation",
    "models",
    "learning",
    "training",
    "evaluation",
    "experiments",
    "live",
    "integrations",
    "compute",
)
SUBPACKAGE_GUIDES = (
    "scripts/research/analysis/README.md",
    "compute/environment/README.md",
    "decisioning/adapters/README.md",
    "experiments/orchestration/README.md",
    "market_data/loading/README.md",
    "market_data/cache/README.md",
    "market_data/transforms/README.md",
    "market_data/splits/README.md",
    "features/context/README.md",
    "features/pipeline/README.md",
    "features/technical/README.md",
    "features/po3/README.md",
    "compute/slurm/README.md",
    "integrations/mt5/README.md",
    "integrations/mt5/adapters/README.md",
    "integrations/mt5/cli/README.md",
    "integrations/mt5/domain/README.md",
    "integrations/mt5/robot/README.md",
    "learning/supervised/README.md",
    "live/runtime/README.md",
    "market_data/commands/README.md",
    "models/auxiliary/README.md",
    "models/factory/README.md",
    "models/runtime/README.md",
    "trading/orders/README.md",
    "trading/execution/README.md",
    "trading/risk/README.md",
    "simulation/environment/README.md",
    "simulation/contracts/README.md",
    "simulation/backtest/README.md",
    "simulation/backtest/cross_validation/README.md",
    "models/encoders/README.md",
    "learning/rl/README.md",
    "training/runner/README.md",
    "training/setup/README.md",
    "training/callbacks/README.md",
    "evaluation/rollout/README.md",
    "evaluation/reporting/README.md",
    "evaluation/plotting/README.md",
    "evaluation/reanalysis/README.md",
    "experiments/variants/README.md",
    "experiments/runs/README.md",
    "trading/account/README.md",
    "trading/baselines/README.md",
    "trading/policy/README.md",
    "trading/positions/README.md",
    "trading/strategies/README.md",
    "training/artifacts/README.md",
    "training/configuration/README.md",
    "training/reporting/README.md",
)
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_CODE = re.compile(r"`([^`]+)`")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
SOURCE_ROOTS = (
    ".agents/",
    "artifacts/",
    "compute/",
    "config/",
    "configuration/",
    "decisioning/",
    "evaluation/",
    "experiments/",
    "features/",
    "integrations/",
    "learning/",
    "live/",
    "market_data/",
    "models/",
    "scripts/",
    "simulation/",
    "tests/",
    "tools/",
    "trading/",
    "training/",
)
SOURCE_SUFFIXES = {".py", ".sh", ".toml", ".yaml", ".yml"}
MAINTAINED_DOCS = (
    "README.md",
    "AGENTS.md",
    "ARCHITECTURE.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "SUPPORT.md",
    "docs",
    ".agents",
    "configuration/README.md",
    "artifacts/README.md",
    "market_data/README.md",
    "market_data/loading/README.md",
    "market_data/cache/README.md",
    "market_data/transforms/README.md",
    "market_data/splits/README.md",
    "features/README.md",
    "features/context/README.md",
    "features/pipeline/README.md",
    "features/technical/README.md",
    "features/po3/README.md",
    "trading/orders/README.md",
    "trading/execution/README.md",
    "trading/risk/README.md",
    "trading/README.md",
    "decisioning/README.md",
    "simulation/README.md",
    "simulation/environment/README.md",
    "simulation/contracts/README.md",
    "simulation/backtest/README.md",
    "models/README.md",
    "models/encoders/README.md",
    "learning/README.md",
    "learning/rl/README.md",
    "training/README.md",
    "training/runner/README.md",
    "training/setup/README.md",
    "training/callbacks/README.md",
    "evaluation/README.md",
    "evaluation/metrics/README.md",
    "evaluation/rollout/README.md",
    "evaluation/reporting/README.md",
    "evaluation/plotting/README.md",
    "evaluation/reanalysis/README.md",
    "experiments/README.md",
    "experiments/variants/README.md",
    "experiments/runs/README.md",
    "live/README.md",
    "integrations/README.md",
    "integrations/mt5/README.md",
    "compute/README.md",
    "compute/slurm/README.md",
    "compute/environment/README.md",
    "decisioning/adapters/README.md",
    "experiments/orchestration/README.md",
    "integrations/mt5/adapters/README.md",
    "integrations/mt5/cli/README.md",
    "integrations/mt5/domain/README.md",
    "integrations/mt5/robot/README.md",
    "learning/supervised/README.md",
    "live/runtime/README.md",
    "market_data/commands/README.md",
    "models/auxiliary/README.md",
    "models/factory/README.md",
    "models/runtime/README.md",
    "simulation/backtest/cross_validation/README.md",
    "trading/account/README.md",
    "trading/baselines/README.md",
    "trading/policy/README.md",
    "trading/positions/README.md",
    "trading/strategies/README.md",
    "training/artifacts/README.md",
    "training/configuration/README.md",
    "training/reporting/README.md",
    "tests/unit/research/README.md",
    "scripts/README.md",
    "scripts/research/analysis/README.md",
)


def maintained_markdown(root: Path) -> tuple[Path, ...]:
    """Return curated documentation, excluding machine evidence snapshots.

    Args:
        root: Repository root that each ``MAINTAINED_DOCS`` entry is resolved against.

    Returns:
        Sorted tuple of unique ``Path`` objects for the Markdown files named by
        ``MAINTAINED_DOCS``. A directory entry contributes every ``.md`` file under it,
        searched recursively. Entries that are neither a Markdown file nor a directory
        under ``root`` are skipped.
    """
    paths: set[Path] = set()
    for item in MAINTAINED_DOCS:
        candidate = root / item
        if candidate.is_file() and candidate.suffix.lower() == ".md":
            paths.add(candidate)
        elif candidate.is_dir():
            paths.update(path for path in candidate.rglob("*.md"))
    return tuple(sorted(paths))


def outside_fenced_code(lines: list[str]) -> tuple[tuple[int, str], ...]:
    """Return source lines outside Markdown fenced code examples.

    Args:
        lines: Document lines without line terminators, in file order.

    Returns:
        Tuple of ``(line_number, line)`` pairs with 1-based line numbers. Fence delimiter
        lines and every line between an opening fence and its closing fence are omitted.
        A fence closes only on a delimiter that uses the same character and is at least
        as long as the opening delimiter.
    """
    visible: list[tuple[int, str]] = []
    fence_char: str | None = None
    fence_length = 0
    for line_number, line in enumerate(lines, 1):
        match = FENCE.match(line)
        if fence_char is None:
            if match:
                marker = match.group(1)
                fence_char, fence_length = marker[0], len(marker)
            else:
                visible.append((line_number, line))
        elif match:
            marker = match.group(1)
            if marker[0] == fence_char and len(marker) >= fence_length:
                fence_char, fence_length = None, 0
    return tuple(visible)


def broken_links(document: Path) -> list[tuple[int, str]]:
    """Find missing relative targets; external and fragment-only links are skipped.

    Args:
        document: Markdown or Jupyter notebook (``.ipynb``) file to scan. For a notebook,
            the source of every cell is flattened into one list of lines.

    Returns:
        List of ``(line_number, target)`` pairs for relative link targets that do not
        resolve. A target resolves when it exists as written or with a ``.md``,
        ``.ipynb``, or ``.rst`` suffix, or as ``index.md`` or ``index.rst`` inside it.
        Links with a scheme or host are skipped, as are links with no path component.
        Line numbers are positions in the scanned lines, which for a notebook is the
        flattened source rather than the cell index. Links inside fenced code are ignored.
    """
    failures: list[tuple[int, str]] = []
    if document.suffix == ".ipynb":
        notebook = json.loads(document.read_text(encoding="utf-8"))
        source_lines = [
            source_line
            for cell in notebook.get("cells", [])
            for source_line in (
                "".join(cell.get("source", []))
                if isinstance(cell.get("source", ""), list)
                else str(cell.get("source", ""))
            ).splitlines()
        ]
    else:
        source_lines = document.read_text(encoding="utf-8").splitlines()
    for line_number, line in outside_fenced_code(source_lines):
        for match in LINK.finditer(line):
            target = match.group(1).strip().split(maxsplit=1)[0].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            path = (document.parent / unquote(parsed.path)).resolve()
            candidates = (
                path,
                path.with_suffix(".md"),
                path.with_suffix(".ipynb"),
                path.with_suffix(".rst"),
                path / "index.md",
                path / "index.rst",
            )
            if not any(candidate.exists() for candidate in candidates):
                failures.append((line_number, target))
    return failures


def missing_source_paths(document: Path) -> list[tuple[int, str]]:
    """Find stale, explicit source/config paths in maintained prose.

    Args:
        document: Markdown file whose lines outside fenced code are scanned.

    Returns:
        List of ``(line_number, token)`` pairs for inline code spans that name a file
        under one of ``SOURCE_ROOTS`` with a suffix in ``SOURCE_SUFFIXES`` and that do not
        exist under the repository root. Spans containing ``<``, ``>``, ``*``, or ``{``
        are treated as templates and skipped.
    """
    failures: list[tuple[int, str]] = []
    lines = document.read_text(encoding="utf-8").splitlines()
    for line_number, line in outside_fenced_code(lines):
        for match in INLINE_CODE.finditer(line):
            words = match.group(1).split(maxsplit=1)
            if not words:
                continue
            token = words[0].rstrip(".,;)")
            token = token.split("::", maxsplit=1)[0]
            if ":" in token:
                token = token.split(":", maxsplit=1)[0]
            if (
                token.startswith(SOURCE_ROOTS)
                and not any(marker in token for marker in ("<", ">", "*", "{"))
                and Path(token).suffix in SOURCE_SUFFIXES
                and not (ROOT / token).exists()
            ):
                failures.append((line_number, token))
    return failures


SOURCE_LINE_LINK = re.compile(r"\]\(([^)\s#]+\.py)#L(\d+)\)")
LINK_TARGET = re.compile(r"\]\([^)]*\)")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def definition_spans(source: Path) -> tuple[tuple[str, int, int], ...]:
    """List each named class, function, or assignment with the lines it spans.

    Args:
        source: Python source file to parse with ``ast``.

    Returns:
        Tuple of ``(name, start_line, end_line)`` triples, one for each class, function,
        simple assignment, or annotated assignment anywhere in the module tree. The start
        line of a class or function includes its decorator lines. Only plain ``Name``
        assignment targets are recorded.
    """
    spans: list[tuple[str, int, int]] = []
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Decorators sit above ``lineno``; parametrize cases live there and belong to the test.
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            spans.append((node.name, start, node.end_lineno or node.lineno))
        elif isinstance(node, ast.Assign):
            spans.extend(
                (target.id, node.lineno, node.end_lineno or node.lineno)
                for target in node.targets
                if isinstance(target, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            spans.append((node.target.id, node.lineno, node.end_lineno or node.lineno))
    return tuple(spans)


def stale_source_anchors(root: Path) -> list[str]:
    """Find `source.py#Lnn` links that no longer land inside a definition the row names.

    An anchor passes when its line lies within a class, function, or assignment whose
    name appears on the same row; that covers definition lines and call sites inside a
    named caller. Generated pages carry these anchors from the AST, so a failure means
    the page was not rebuilt after the source moved. Rebuild it with --write.

    Args:
        root: Repository root. The ``docs/`` tree under it is scanned for Markdown pages,
            skipping ``_build`` output.

    Returns:
        List of failure messages, each formatted as ``"<page>:<line>: <reason>"`` with the
        page relative to ``root``. The reason is a missing source file, a stale anchor
        (with the line or lines where the row's names start), or an anchor that is not
        inside any definition the row names. An empty list means every anchor resolves.
    """
    failures: list[str] = []
    definitions: dict[Path, tuple[tuple[str, int, int], ...]] = {}
    for document in sorted((root / "docs").rglob("*.md")):
        if "_build" in document.parts:
            continue
        where = document.relative_to(root)
        lines = document.read_text(encoding="utf-8").splitlines()
        for line_number, line in outside_fenced_code(lines):
            for match in SOURCE_LINE_LINK.finditer(line):
                source_path, anchor = match.group(1), int(match.group(2))
                target = (document.parent / source_path).resolve()
                if not target.is_file():
                    failures.append(f"{where}:{line_number}: missing source file {source_path}")
                    continue
                if target not in definitions:
                    definitions[target] = definition_spans(target)
                spans = definitions[target]
                names = set(IDENTIFIER.findall(LINK_TARGET.sub("]", line)))
                if any(name in names and start <= anchor <= end for name, start, end in spans):
                    continue
                found = sorted({start for name, start, _ in spans if name in names})
                if found:
                    failures.append(
                        f"{where}:{line_number}: stale source anchor {source_path}#L{anchor}; "
                        f"the row's names start at line(s) {', '.join(map(str, found))}"
                    )
                else:
                    failures.append(
                        f"{where}:{line_number}: source anchor {source_path}#L{anchor} is not "
                        "inside any definition the row names"
                    )
    return failures


MODULE_PAGE_SECTIONS = (
    "Purpose",
    "Inputs and outputs",
    "Public API",
    "Configuration",
    "Invariants",
    "Failure modes",
    "Tests",
    "Limitations",
    "Implementation reference",
)
NON_PACKAGE_MODULE_PAGES = frozenset({"README.md", "repository_layout.md"})
LEVEL_TWO_HEADING = re.compile(r"^## (.+?)\s*$")


def module_page_gaps(document: Path) -> list[str]:
    """Return required package-page sections that are missing or out of order.

    Args:
        document: Package reference page in Markdown.

    Returns:
        List of names from ``MODULE_PAGE_SECTIONS`` that are either absent from the page's
        level-two headings or found only before the section matched ahead of them. The
        list is empty when every section appears in the required order.
    """
    lines = document.read_text(encoding="utf-8").splitlines()
    headings = [
        match.group(1)
        for _, line in outside_fenced_code(lines)
        if (match := LEVEL_TWO_HEADING.match(line))
    ]
    gaps: list[str] = []
    position = 0
    for section in MODULE_PAGE_SECTIONS:
        if section in headings[position:]:
            position = headings.index(section, position) + 1
        else:
            gaps.append(section)
    return gaps


DOCUMENT_SECTIONS = (
    "api",
    "architecture",
    "concepts",
    "decisions",
    "deployment",
    "how-to",
    "operations",
    "reference",
    "research",
    "security",
    "subjects",
    "tutorials",
)
DOCUMENT_ROOT_PAGES = frozenset({"README.md", "index.md"})
SECTION_ENTRY_PAGES = ("README.md", "index.md")
RETIRED_DOCUMENT_PATHS = (
    "docs/framework/",
    "docs/learn/",
    "docs/reproduce/",
    "docs/modules/",
    "docs/subjects/qa/",
    "docs/config.md",
    "docs/glossary.md",
    "docs/model_variants.md",
    "docs/distributional_methodology.md",
    "docs/architecture.md",
    "docs/reproducibility.md",
)


def information_architecture_errors(root: Path) -> list[str]:
    """Return layout failures: every page sits in a named section, and each section has an entry page.

    Args:
        root: Repository root whose ``docs/`` directory is checked.

    Returns:
        List of error strings. Each one names a ``docs/`` subdirectory that is not in
        ``DOCUMENT_SECTIONS`` or has no ``README.md`` or ``index.md`` entry page, or a
        top-level Markdown file other than ``README.md`` or ``index.md``. Directories whose
        names start with ``_`` or ``.`` are ignored. The list is empty when the layout
        conforms.
    """
    errors: list[str] = []
    for path in sorted((root / "docs").iterdir()):
        if path.is_dir():
            if path.name.startswith(("_", ".")):
                continue
            if path.name not in DOCUMENT_SECTIONS:
                errors.append(
                    f"docs/{path.name}: not a documentation section; expected one of {', '.join(DOCUMENT_SECTIONS)}"
                )
            elif not any((path / entry).is_file() for entry in SECTION_ENTRY_PAGES):
                errors.append(f"docs/{path.name}: section has no README.md or index.md entry page")
        elif path.suffix == ".md" and path.name not in DOCUMENT_ROOT_PAGES:
            errors.append(f"docs/{path.name}: top-level pages must be index.md or README.md")
    return errors


def retired_path_errors(root: Path) -> list[str]:
    """Return references to documentation paths that the restructure retired.

    Args:
        root: Repository root. Its maintained Markdown documents, as selected by
            ``maintained_markdown``, are searched.

    Returns:
        List of ``"<relative path>: references retired path <path>"`` messages, one for
        each ``RETIRED_DOCUMENT_PATHS`` entry that occurs in a maintained document. The
        list is empty when no retired path is referenced.
    """
    errors: list[str] = []
    for document in maintained_markdown(root):
        text = document.read_text(encoding="utf-8")
        for retired in RETIRED_DOCUMENT_PATHS:
            if retired in text:
                errors.append(f"{document.relative_to(root)}: references retired path {retired}")
    return errors


def validate(root: Path) -> list[str]:
    """Return documentation contract failures for a repository tree.

    Args:
        root: Repository root to validate.

    Returns:
        List of human-readable failure strings. The list covers package and subpackage
        guides, local links and source paths in maintained Markdown, required sections of
        package reference pages, the docs root index, notebook links, the information
        architecture, retired paths, source anchors, and Mermaid blocks. An empty list means
        every check passed.
    """
    errors: list[str] = []
    for package in PACKAGES:
        readme = root / package / "README.md"
        if not readme.is_file():
            errors.append(f"missing package guide: {readme.relative_to(root)}")
    for guide in SUBPACKAGE_GUIDES:
        if not (root / guide).is_file():
            errors.append(f"missing subpackage guide: {guide}")
    for document in maintained_markdown(root):
        for line_number, target in broken_links(document):
            errors.append(
                f"{document.relative_to(root)}:{line_number}: missing local link {target}"
            )
        for line_number, target in missing_source_paths(document):
            errors.append(
                f"{document.relative_to(root)}:{line_number}: missing source path {target}"
            )
    for page in sorted((root / "docs/reference/packages").glob("*.md")):
        if page.name in NON_PACKAGE_MODULE_PAGES:
            continue
        for section in module_page_gaps(page):
            errors.append(
                f"{page.relative_to(root)}: section '{section}' is missing or out of order"
            )
    index = root / "docs/index.md"
    if index.is_file():
        index_text = index.read_text(encoding="utf-8")
        required_sections = (
            "tutorials/README",
            "how-to/README",
            "concepts/README",
            "architecture/README",
            "reference/README",
            "api/index",
            "research/README",
            "operations/README",
            "deployment/README",
        )
        if ":glob:" in index_text:
            errors.append("docs/index.md: root navigation must use explicit page references")
        for section in required_sections:
            if section not in index_text:
                errors.append(f"docs/index.md: missing primary destination {section}")
        if "operations/README" not in index_text:
            errors.append("docs/index.md: operations portal is not reachable from the site root")
    for notebook in sorted(
        path for path in (root / "docs").rglob("*.ipynb") if "_build" not in path.parts
    ):
        for line_number, target in broken_links(notebook):
            errors.append(
                f"{notebook.relative_to(root)}:{line_number}: missing local link {target}"
            )
    errors.extend(information_architecture_errors(root))
    errors.extend(retired_path_errors(root))
    errors.extend(stale_source_anchors(root))
    errors.extend(validate_mermaid(root))
    return errors


def main() -> int:
    """Run the maintained documentation link and package-guide checks.

    Returns:
        ``0`` when ``validate`` reports no errors for the repository root. Otherwise ``1``,
        after printing each failure to standard output. On success the count of maintained
        pages is printed instead.
    """
    errors = validate(ROOT)
    if errors:
        print("Documentation checks failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        f"Documentation links and package guides are valid ({len(maintained_markdown(ROOT))} pages)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
