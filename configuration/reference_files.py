"""Read registered reference files from the checkout or from the installed package."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

_CHECKOUT_ROOT = Path(__file__).resolve().parents[1]


def read_reference_text(repo_relative: str, package: str, resource: str) -> str:
    """Return a reference file's text from the checkout when present, else from the package.

    Args:
        repo_relative: Path below the repository root, such as ``config/fomc_statement_dates.yaml``.
        package: Importable package that ships the file as ``_resources/<resource>``.
        resource: File name inside that package's ``_resources`` folder.

    Returns:
        The file text.
    """
    checkout_file = _CHECKOUT_ROOT / repo_relative
    if checkout_file.is_file():
        return checkout_file.read_text(encoding="utf-8")
    return files(package).joinpath("_resources", resource).read_text(encoding="utf-8")
