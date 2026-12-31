"""Environment check behind ``qrl doctor``.

The report covers the default configuration, the interpreter and its architecture,
the numerical packages, the configured data and cache directories, and the Slurm
tools on ``PATH``. The configuration and Python-version checks are required and fail
the command; everything else is reported as a warning or as a passing detail.
Nothing is created, and torch is never imported just to report on it.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import platform
import re
import shutil
import sys
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from omegaconf import DictConfig

Status = Literal["ok", "warn", "fail"]

# Mirrors the venv selection in tools/check: each machine type uses one project venv.
VENV_BY_MACHINE: dict[str, str] = {
    "x86_64": ".venv-x86",
    "aarch64": ".venv-arm",
    "arm64": ".venv-arm",
}
KNOWN_VENVS = frozenset(VENV_BY_MACHINE.values())
PACKAGES: tuple[str, ...] = ("numpy", "pandas", "torch", "qrl_native", "MetaTrader5")
OPTIONAL_PACKAGES = frozenset({"MetaTrader5"})
SLURM_TOOLS: tuple[str, ...] = ("sinfo", "squeue")


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One line of the doctor report.

    Attributes:
        name: Short check name shown in the first column.
        status: ``ok``, ``warn``, or ``fail``.
        detail: Human-readable explanation of the result.
        required: Whether a ``fail`` on this check makes the command exit 1.
    """

    name: str
    status: Status
    detail: str
    required: bool = False

    def as_dict(self) -> dict[str, object]:
        """Return the result as a JSON-serialisable mapping.

        Returns:
            The name, status, detail, and required flag of this result.
        """
        return asdict(self)


def _repository_root() -> Path | None:
    """Return the source checkout that contains this module, or ``None`` outside one.

    Returns:
        The directory holding ``pyproject.toml`` above ``qrl/``, or ``None``.
    """
    from configuration.paths import repository_root

    try:
        return repository_root(Path(__file__))
    except FileNotFoundError:
        return None


def _parse_minimum(spec: str) -> tuple[int, ...] | None:
    """Parse a simple ``>=X.Y[.Z]`` requirement into its version tuple.

    Args:
        spec: The ``requires-python`` specifier from pyproject.toml.

    Returns:
        The minimum version, or ``None`` when the specifier is not a single lower bound.
    """
    match = re.fullmatch(r">=\s*(\d+(?:\.\d+)*)", spec.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _python_version_result(current: tuple[int, ...], requires_python: str | None) -> CheckResult:
    """Compare the running interpreter with the project's ``requires-python``.

    Args:
        current: The running interpreter version, for example ``(3, 12, 14)``.
        requires_python: The specifier from pyproject.toml, or ``None`` when it is missing.

    Returns:
        A required check result: ``ok`` when the interpreter is new enough, ``fail`` when not.
    """
    version = ".".join(str(part) for part in current)
    location = f"{version} at {sys.executable}"
    if requires_python is None:
        return CheckResult(
            "python version", "warn", f"{location}; requires-python not found", required=True
        )
    minimum = _parse_minimum(requires_python)
    if minimum is None:
        return CheckResult(
            "python version",
            "warn",
            f"{location}; requires-python {requires_python!r} is not a simple lower bound",
            required=True,
        )
    if current[: len(minimum)] >= minimum:
        return CheckResult(
            "python version",
            "ok",
            f"{location} (requires-python {requires_python})",
            required=True,
        )
    return CheckResult(
        "python version",
        "fail",
        f"{location}; requires-python {requires_python} is not met",
        required=True,
    )


def _check_python_version() -> CheckResult:
    """Check the running interpreter against pyproject.toml's ``requires-python``.

    Returns:
        The required Python-version check result.
    """
    root = _repository_root()
    requires_python: str | None = None
    if root is not None:
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        table = project.get("project")
        value = table.get("requires-python") if isinstance(table, dict) else None
        requires_python = value if isinstance(value, str) else None
    return _python_version_result(tuple(sys.version_info[:3]), requires_python)


def _venv_architecture_result(machine: str, venv_name: str | None) -> CheckResult:
    """Compare the machine architecture with the project venv directory name.

    A mismatch is a warning because tools/check skips a venv that does not match
    the machine and falls back to ``uv``; it does not stop the run.

    Args:
        machine: Machine architecture, as reported by ``platform.machine()``.
        venv_name: Directory name of the running virtualenv, or ``None`` outside one.

    Returns:
        A non-required check result.
    """
    expected = VENV_BY_MACHINE.get(machine)
    if expected is None:
        return CheckResult(
            "venv architecture", "warn", f"{machine}: no venv convention in tools/check"
        )
    if venv_name is None:
        return CheckResult(
            "venv architecture",
            "warn",
            f"{machine}; not inside a virtualenv, so {expected} cannot be confirmed",
        )
    if venv_name in KNOWN_VENVS and venv_name != expected:
        return CheckResult(
            "venv architecture",
            "warn",
            f"{machine} expects {expected}, but the interpreter runs from {venv_name}; "
            "tools/check would skip this venv",
        )
    if venv_name not in KNOWN_VENVS:
        return CheckResult(
            "venv architecture",
            "ok",
            f"{machine}; venv {venv_name} is not a project-named venv, no convention applies",
        )
    return CheckResult("venv architecture", "ok", f"{machine} matches venv {venv_name}")


def _check_venv_architecture() -> CheckResult:
    """Check that the running virtualenv matches this machine's architecture.

    Returns:
        The architecture-versus-venv check result.
    """
    venv_name = Path(sys.prefix).name if sys.prefix != sys.base_prefix else None
    return _venv_architecture_result(platform.machine(), venv_name)


def _check_configuration() -> CheckResult:
    """Load the default configuration through the repository loader.

    Returns:
        A required check result: ``ok`` when the default configuration loads and validates.
    """
    try:
        from configuration import load_config

        load_config()
    except Exception as exc:
        return CheckResult(
            "configuration",
            "fail",
            f"default configuration failed to load: {type(exc).__name__}: {exc}",
            required=True,
        )
    return CheckResult("configuration", "ok", "default configuration loads and validates", True)


def _check_packages() -> list[CheckResult]:
    """Report whether the numerical and optional packages are installed, without importing them.

    Returns:
        One result per package in ``PACKAGES``.
    """
    results: list[CheckResult] = []
    for name in PACKAGES:
        if name in sys.modules:
            present = sys.modules[name] is not None
        else:
            present = importlib.util.find_spec(name) is not None
        if present:
            detail = "installed"
            if name == "qrl_native":
                try:
                    mod = importlib.import_module("qrl_native")
                    abi = mod.shared_data_abi_version()
                    sem = mod.environment_semantics_version()
                    detail = f"installed (abi={abi}, env_semantics={sem})"
                except Exception as exc:
                    detail = f"installed (ABI check failed: {type(exc).__name__})"
            results.append(CheckResult(f"package {name}", "ok", detail))
        elif name in OPTIONAL_PACKAGES:
            results.append(CheckResult(f"package {name}", "warn", "not installed (optional)"))
        else:
            results.append(CheckResult(f"package {name}", "warn", "not installed"))
    return results


def _check_torch_cuda() -> CheckResult:
    """Report CUDA availability only when torch is already imported in this process.

    Importing torch just to answer this question is slow, so an unimported torch is reported
    as not checked rather than loaded.

    Returns:
        A non-required check result.
    """
    if "torch" not in sys.modules:
        return CheckResult(
            "torch cuda",
            "warn",
            "not checked: torch is not imported in this process, and importing it is slow",
        )
    torch = importlib.import_module("torch")
    if bool(torch.cuda.is_available()):
        return CheckResult("torch cuda", "ok", "CUDA is available")
    return CheckResult("torch cuda", "warn", "CUDA is not available to torch in this process")


def _data_directory_results(cfg: DictConfig, root: Path) -> list[CheckResult]:
    """Report whether each configured data and cache directory exists. Never creates one.

    Args:
        cfg: Loaded configuration whose ``data.raw_dir`` and ``data.cache_dir`` are read.
        root: Directory that relative configured paths are resolved against.

    Returns:
        One non-required result per configured directory.
    """
    results: list[CheckResult] = []
    for key, value in (("data.raw_dir", cfg.data.raw_dir), ("data.cache_dir", cfg.data.cache_dir)):
        path = root / str(value)
        if path.is_dir():
            results.append(CheckResult(key, "ok", f"{path} exists"))
        elif path.exists():
            results.append(CheckResult(key, "warn", f"{path} exists but is not a directory"))
        else:
            results.append(CheckResult(key, "warn", f"{path} does not exist (not created)"))
    return results


def _check_data_directories() -> list[CheckResult]:
    """Report the data and cache directories named by the default configuration.

    Returns:
        One result per configured directory, or a single warning if the inputs are unavailable.
    """
    try:
        from configuration import load_config

        cfg = load_config()
    except Exception as exc:
        return [CheckResult("data directories", "warn", f"skipped: {type(exc).__name__}: {exc}")]
    root = _repository_root()
    if root is None:
        return [
            CheckResult(
                "data directories",
                "warn",
                "skipped: no pyproject.toml above qrl/ to resolve relative paths against",
            )
        ]
    return _data_directory_results(cfg, root)


def _check_slurm() -> CheckResult:
    """Report whether the Slurm query tools are on ``PATH``. The tools are not run.

    Returns:
        A non-required check result.
    """
    missing = [tool for tool in SLURM_TOOLS if shutil.which(tool) is None]
    if missing:
        return CheckResult(
            "slurm tools", "warn", f"not on PATH: {', '.join(missing)} (expected off the cluster)"
        )
    return CheckResult("slurm tools", "ok", f"{' and '.join(SLURM_TOOLS)} on PATH")


def run_checks(*, check_cuda: bool = True) -> list[CheckResult]:
    """Run every doctor check in report order.

    A check that raises is converted to a result rather than aborting the report: a
    required check then fails, and any other check warns.

    Args:
        check_cuda: Whether to inspect CUDA when torch is already loaded.

    Returns:
        The results of all checks, in the order they are reported.
    """
    groups: tuple[tuple[str, bool, Callable[[], list[CheckResult]]], ...] = (
        ("configuration", True, lambda: [_check_configuration()]),
        ("python version", True, lambda: [_check_python_version()]),
        ("venv architecture", False, lambda: [_check_venv_architecture()]),
        ("packages", False, _check_packages),
        (
            "torch cuda",
            False,
            lambda: [
                _check_torch_cuda()
                if check_cuda
                else CheckResult("torch cuda", "warn", "not checked in this process")
            ],
        ),
        ("data directories", False, _check_data_directories),
        ("slurm tools", False, lambda: [_check_slurm()]),
    )
    results: list[CheckResult] = []
    for label, required, check in groups:
        try:
            results.extend(check())
        except Exception as exc:
            status: Status = "fail" if required else "warn"
            results.append(
                CheckResult(label, status, f"check raised {type(exc).__name__}: {exc}", required)
            )
    return results


def format_table(results: list[CheckResult]) -> str:
    """Render the results as a plain table with one line per check.

    Args:
        results: Results to render.

    Returns:
        The header line followed by one line per result.
    """
    name_width = max((len(result.name) for result in results), default=5)
    lines = [f"{'status':<7}{'check':<{name_width}}  detail"]
    lines.extend(
        f"{result.status:<7}{result.name:<{name_width}}  {result.detail}" for result in results
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the environment check and print the report.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads ``sys.argv[1:]``.

    Returns:
        ``0`` when no required check failed, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="qrl doctor",
        description="Check configuration, interpreter, packages, data paths, and Slurm tools.",
    )
    parser.add_argument("--json", action="store_true", help="print the results as a JSON list")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    results = run_checks()
    if args.json:
        print(json.dumps([result.as_dict() for result in results], indent=2))
    else:
        print(format_table(results))
    failed = any(result.required and result.status == "fail" for result in results)
    return 1 if failed else 0
