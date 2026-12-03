"""Verified code identity of registry attempts: the source closure digest of the producing code.

A publisher declares the code identity of an attempt. The registry does not take the declared
string on trust. It recomputes the digest of the registry source seeds and every project module
they import (:func:`features.source_identity.code_digest`) and refuses a declared identity that
does not match. The digest uses project-relative paths, so it does not depend on where the
checkout lives. Any edit to a module on the closure changes the digest, and so does an
uncommitted edit, so a result from a modified tree cannot claim the committed identity.

The attempt key format is unaffected: attempt ids still name the resume identity only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from features.source_identity import PROJECT_ROOT, code_digest

from .records import RegistryIntegrityError

CODE_IDENTITY_PREFIX = "source-closure-sha256:"

# Source trees that run the code producing registry rows: artifact storage, evaluation, the
# experiment and training runners, the simulator and the decision and learning code they call.
REGISTRY_SEED_NAMES: tuple[str, ...] = (
    "artifacts",
    "configuration",
    "decisioning",
    "evaluation",
    "experiments",
    "features",
    "learning",
    "market_data",
    "models",
    "simulation",
    "trading",
    "training",
)
REGISTRY_SEED_DIRS: tuple[Path, ...] = tuple(PROJECT_ROOT / name for name in REGISTRY_SEED_NAMES)


class CodeIdentityMismatchError(RegistryIntegrityError):
    """A declared code identity differs from the source tree it claims to describe."""


def current_code_identity(
    seed_dirs: Sequence[Path] = REGISTRY_SEED_DIRS,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Return the code identity of the source tree as it is on disk now.

    Args:
        seed_dirs: Source trees whose closure defines the identity.
        project_root: Project root that module names and identity paths resolve against.

    Returns:
        The prefixed hexadecimal closure digest.
    """
    return CODE_IDENTITY_PREFIX + code_digest(seed_dirs, project_root)


def verify_code_identity(
    declared: str,
    *,
    seed_dirs: Sequence[Path] = REGISTRY_SEED_DIRS,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Return the declared code identity when it matches the source tree on disk.

    Args:
        declared: Code identity the publisher declares for the attempt.
        seed_dirs: Source trees whose closure defines the identity.
        project_root: Project root that module names and identity paths resolve against.

    Returns:
        The declared identity, unchanged.

    Raises:
        ValueError: If the declared identity is empty.
        CodeIdentityMismatchError: If the declared identity differs from the current source tree.
    """
    if not declared:
        raise ValueError("code identity must be non-empty")
    expected = current_code_identity(seed_dirs, project_root)
    if declared != expected:
        raise CodeIdentityMismatchError(
            f"declared code identity {declared!r} does not match the source tree {expected!r}"
        )
    return declared


__all__ = [
    "CODE_IDENTITY_PREFIX",
    "CodeIdentityMismatchError",
    "REGISTRY_SEED_DIRS",
    "current_code_identity",
    "verify_code_identity",
]
