"""Aggregate configuration checks behind ``qrl config validate``.

The checks cover the default configuration, the registered studies, and the agent
profiles and rules. Each check calls the same function its own surface uses, so this
command adds no second definition of validity. Checks that read ``tools/`` are skipped
with a reason when it is absent, as in an installed wheel. The command exits ``1`` when
any check fails and ``0`` otherwise; skipped checks do not fail it.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal

Status = Literal["ok", "fail", "skipped"]


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One line of the validation report.

    Attributes:
        name: Short check name shown in the first column.
        status: ``ok``, ``fail``, or ``skipped``.
        detail: Human-readable explanation of the result.
    """

    name: str
    status: Status
    detail: str

    def as_dict(self) -> dict[str, str]:
        """Return the result as a JSON-serialisable mapping.

        Returns:
            The name, status, and detail of this result.
        """
        return asdict(self)


def _source_root() -> Path | None:
    """Return the source checkout that contains this module, or ``None`` outside one.

    Returns:
        The repository root, or ``None`` when this module is not inside a source checkout.
    """
    from configuration.paths import repository_root

    try:
        return repository_root(Path(__file__))
    except FileNotFoundError:
        return None


def _tools_directory() -> Path | None:
    """Return the checkout's ``tools/`` directory, or ``None`` when it is not present.

    Returns:
        The ``tools/`` directory, or ``None`` when there is no checkout or it has no ``tools/``.
    """
    root = _source_root()
    if root is None or not (root / "tools").is_dir():
        return None
    return root / "tools"


def _check_configuration() -> CheckResult:
    """Load and validate the default configuration through the repository loader.

    Returns:
        A ``configuration`` result: ``ok`` when the configuration loads, otherwise ``fail``
        with the loader's error.
    """
    try:
        from configuration import load_config

        load_config()
    except Exception as exc:
        return CheckResult(
            "configuration",
            "fail",
            f"default configuration failed to load: {type(exc).__name__}: {exc}",
        )
    return CheckResult("configuration", "ok", "default configuration loads and validates")


def _check_studies() -> CheckResult:
    """Validate the registered studies with the function ``qrl-study validate`` uses.

    Returns:
        A ``studies`` result: ``ok`` with the study count, ``skipped`` outside a source
        checkout, or ``fail`` with the catalog error.
    """
    root = _source_root()
    if root is None:
        return CheckResult(
            "studies",
            "skipped",
            "no pyproject.toml above qrl/; registered studies need a source checkout",
        )
    try:
        from research_tools.studies.study_catalog import validate_study_catalog

        study_ids = validate_study_catalog(root)
    except Exception as exc:
        return CheckResult("studies", "fail", f"{type(exc).__name__}: {exc}")
    return CheckResult("studies", "ok", f"validated {len(study_ids)} registered studies")


def _load_script(path: Path) -> ModuleType:
    """Import a ``tools/agent`` script by path; the scripts have no ``.py`` suffix.

    Args:
        path: The script file under ``tools/agent``.

    Returns:
        The loaded module, with its ``main`` callable available.

    Raises:
        ImportError: When no import spec can be built for the file.
    """
    name = f"qrl_tools_{path.name.replace('-', '_')}"
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _run_agent_script(name: str) -> CheckResult:
    """Run one ``tools/agent`` validator's ``main`` and map its exit status to a result.

    Args:
        name: The validator's file name under ``tools/agent``.

    Returns:
        A result named after the validator: ``skipped`` without a checkout, ``fail`` when
        the file is missing, raises, or exits non-zero, otherwise ``ok``.
    """
    tools = _tools_directory()
    if tools is None:
        return CheckResult(
            name,
            "skipped",
            "tools/ is missing (installed wheel); this check needs a source checkout",
        )
    script = tools / "agent" / name
    if not script.is_file():
        return CheckResult(name, "fail", f"{script} not found")
    out, err = io.StringIO(), io.StringIO()
    try:
        module = _load_script(script)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = module.main()
    except Exception as exc:
        return CheckResult(name, "fail", f"check raised {type(exc).__name__}: {exc}")
    if code == 0:
        return CheckResult(name, "ok", out.getvalue().strip() or "passed")
    problems = "; ".join(line.strip() for line in err.getvalue().splitlines() if line.strip())
    return CheckResult(name, "fail", problems or f"exited with status {code}")


def _check_profiles() -> CheckResult:
    """Check agent role parity and profile syntax through ``validate-profiles``.

    Returns:
        The ``validate-profiles`` result.
    """
    return _run_agent_script("validate-profiles")


def _check_rules() -> CheckResult:
    """Check agent rule frontmatter and links through ``validate-rules``.

    Returns:
        The ``validate-rules`` result.
    """
    return _run_agent_script("validate-rules")


def run_checks() -> list[CheckResult]:
    """Run every configuration check in report order.

    A check that raises is converted to a failing result rather than aborting the report.

    Returns:
        The results of all checks, in the order they are reported.
    """
    checks: tuple[tuple[str, Callable[[], CheckResult]], ...] = (
        ("configuration", _check_configuration),
        ("studies", _check_studies),
        ("profiles", _check_profiles),
        ("rules", _check_rules),
    )
    results: list[CheckResult] = []
    for label, check in checks:
        try:
            results.append(check())
        except Exception as exc:
            results.append(CheckResult(label, "fail", f"check raised {type(exc).__name__}: {exc}"))
    return results


def format_table(results: list[CheckResult]) -> str:
    """Render the results with one line per check.

    Args:
        results: Results to render.

    Returns:
        One line per result, with status, name, and detail.
    """
    name_width = max((len(result.name) for result in results), default=5)
    return "\n".join(
        f"{result.status:<9}{result.name:<{name_width}}  {result.detail}" for result in results
    )


def main(argv: list[str] | None = None) -> int:
    """Run the configuration checks and print one line per check.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads ``sys.argv[1:]``.

    Returns:
        ``1`` when any check failed, ``0`` otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="qrl config validate",
        description="Validate the default configuration, registered studies, profiles, and rules.",
    )
    parser.add_argument("--json", action="store_true", help="print the results as a JSON list")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    results = run_checks()
    if args.json:
        print(json.dumps([result.as_dict() for result in results], indent=2))
    else:
        print(format_table(results))
    return 1 if any(result.status == "fail" for result in results) else 0
