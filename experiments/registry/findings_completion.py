"""Findings producer: publish research findings that map onto the registry's status vocabulary.

Only the three outcomes the registry already allows are published: ``positive`` becomes
``supported``, ``negative`` becomes ``not_supported`` and ``inconclusive`` stays ``inconclusive``.
Every other source outcome (``null``, ``no_trade``, ``failed``, ``incomplete``, and throughput
statuses) is refused, because the registry cannot store it without a vocabulary change. A finding
with more than one evidence reference is also refused, because the registry stores one reference
per finding and a link table is a schema change.

Refusal leaves the registry unchanged, so no outcome is relabelled silently.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from artifacts.blobs import BlobStore
from evaluation.metrics.study_findings import ResearchFinding

from .publish import _artifact_row, publish_rows
from .records import Publication, RegistryLayout

FINDINGS_PRODUCER = "evaluation.metrics.study_findings"
EVIDENCE_MEDIA_TYPE = "application/octet-stream"
STATUS_MAP = {"positive": "supported", "negative": "not_supported", "inconclusive": "inconclusive"}


def registry_status(finding: ResearchFinding) -> str:
    """Return the registry status for a finding, or refuse it.

    Args:
        finding: Validated research finding.

    Returns:
        The registry status for the finding's source outcome.

    Raises:
        ValueError: If the source outcome has no registry status.
    """
    try:
        return STATUS_MAP[finding.status]
    except KeyError:
        raise ValueError(
            f"{finding.finding_id}: outcome {finding.status!r} has no registry status; "
            "the registry vocabulary must be extended before it can be published"
        ) from None


def record_findings(
    root: Path, *, study_id: str, findings: Sequence[ResearchFinding]
) -> Publication:
    """Publish findings of one study into the registry at ``root``.

    Every evidence artifact must already be stored in the registry's blob store; the publication
    refuses a finding whose artifact is missing.

    Args:
        root: Registry root directory.
        study_id: Study the findings belong to; the study must already be published.
        findings: Validated research findings.

    Returns:
        The publication that was stored.

    Raises:
        ValueError: If a finding has an outcome without a registry status, or more than one
            evidence reference, or if no findings are given.
    """
    if not findings:
        raise ValueError("no findings to publish")
    layout = RegistryLayout(root)
    blobs = BlobStore(layout.blobs)
    artifacts: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    for finding in findings:
        status = registry_status(finding)
        if len(finding.evidence) > 1:
            raise ValueError(
                f"{finding.finding_id}: {len(finding.evidence)} evidence references; "
                "the registry stores one per finding until a link table is added"
            )
        evidence_sha = None
        if finding.evidence:
            evidence_sha = finding.evidence[0].sha256
            artifacts.setdefault(
                evidence_sha, _artifact_row(blobs, evidence_sha, EVIDENCE_MEDIA_TYPE)
            )
        rows.append(
            {
                "finding_id": finding.finding_id,
                "study_id": study_id,
                "claim": finding.metric,
                "status": status,
                "evidence_sha256": evidence_sha,
            }
        )
    return publish_rows(
        layout, FINDINGS_PRODUCER, {"artifact_refs": list(artifacts.values()), "findings": rows}
    )


__all__ = ["FINDINGS_PRODUCER", "STATUS_MAP", "record_findings", "registry_status"]
