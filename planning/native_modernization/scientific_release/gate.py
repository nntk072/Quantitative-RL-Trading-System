"""SCIENTIFIC-RELEASE: the release gate, as a checklist that names every blocker.

A scientific release is allowed only when the frozen design, the evidence manifests, the independent
review, the claim register and the reconciled evidence all exist and verify. The gate reads those
artifacts from the paths the caller names and reports each missing or unverified item. It never
marks an item passed by assumption.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Requirement:
    """One gate requirement: an artifact path, and the digest the manifest records for it, if any."""

    name: str
    path: Path
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class Finding:
    """Result of one requirement."""

    name: str
    status: str
    detail: str


def check(requirements: list[Requirement]) -> list[Finding]:
    """Check each requirement and report the status of every one.

    Args:
        requirements: The artifacts the release needs.

    Returns:
        One finding per requirement: ``verified``, ``missing`` or ``digest_mismatch``.
    """
    findings: list[Finding] = []
    for requirement in requirements:
        if not requirement.path.is_file():
            findings.append(Finding(requirement.name, "missing", str(requirement.path)))
            continue
        if requirement.expected_sha256 is not None:
            actual = hashlib.sha256(requirement.path.read_bytes()).hexdigest()
            if actual != requirement.expected_sha256:
                findings.append(Finding(requirement.name, "digest_mismatch", actual))
                continue
        findings.append(Finding(requirement.name, "verified", str(requirement.path)))
    return findings


def release_ready(findings: list[Finding]) -> bool:
    """Return True only when every requirement is verified."""
    return bool(findings) and all(f.status == "verified" for f in findings)


def report(findings: list[Finding]) -> str:
    """Return the findings as a JSON document with the readiness verdict."""
    return json.dumps(
        {
            "ready": release_ready(findings),
            "findings": [finding.__dict__ for finding in findings],
        },
        sort_keys=True,
        indent=2,
    )
