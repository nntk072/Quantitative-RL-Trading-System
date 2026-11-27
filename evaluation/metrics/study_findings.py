"""Link research findings to a frozen design and reconciled evidence.

A finding is a claim row with its estimate, interval, p-value, denominator,
and evidence digests. The validator rejects a finding that does not cite the
frozen design digest, cites unreconciled evidence, changes its denominator
silently, claims a positive result without the declared rule, or mixes
engineering throughput with economic evidence. Negative, null, no-trade,
failed, and incomplete statuses are accepted as outcomes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from evaluation.metrics.study_design import ValidatedDesign

ECONOMIC = "economic"
ENGINEERING_THROUGHPUT = "engineering_throughput"
EVIDENCE_CLASSES: tuple[str, ...] = (ECONOMIC, ENGINEERING_THROUGHPUT)
ECONOMIC_STATUSES = frozenset(
    {"positive", "negative", "null", "no_trade", "failed", "incomplete", "inconclusive"}
)
THROUGHPUT_STATUSES = frozenset({"measured", "failed", "incomplete"})
THROUGHPUT_METRICS = frozenset(
    {
        "env_steps_per_second",
        "full_path_equivalents_per_second",
        "wall_clock_seconds",
        "peak_rss_bytes",
        "batch_size",
    }
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class FindingValidationError(ValueError):
    """Raised with every rule violated by one or more findings."""

    def __init__(self, violations: Iterable[str]) -> None:
        """Store the violations and build the message.

        Args:
            violations: Human-readable violations in discovery order.
        """
        self.violations: tuple[str, ...] = tuple(violations)
        super().__init__("invalid research findings: " + "; ".join(self.violations))


@dataclass(frozen=True)
class EvidenceReference:
    """Digest of one immutable artifact that backs a finding.

    Attributes:
        artifact_kind: Kind of artifact, for example ``trade_ledger`` or ``benchmark_log``.
        sha256: Digest of the artifact bytes or its canonical manifest.
        reconciled: Whether the artifact was reconciled against its source records.
        reconciliation_id: Identifier of the reconciliation record, when reconciled.
    """

    artifact_kind: str
    sha256: str
    reconciled: bool
    reconciliation_id: str | None


@dataclass(frozen=True)
class ResearchFinding:
    """One claim row linked to a frozen design and reconciled evidence.

    Attributes:
        finding_id: Stable identifier of the claim row.
        evidence_class: ``economic`` or ``engineering_throughput``.
        design_sha256: Digest of the frozen design the claim was tested under.
        metric: Metric name as declared in the design, or a throughput metric.
        status: Outcome label; economic and throughput sets are distinct.
        estimate: Observed estimate, or None when the outcome has none.
        lower: Lower interval bound, or None.
        upper: Upper interval bound, or None.
        p_value: Raw p-value of the declared test, or None.
        adjusted_p_value: Multiplicity-adjusted p-value, or None.
        expected_units: Denominator declared by the design, or None for benchmarks.
        observed_units: Units with a valid value, or None for benchmarks.
        hard_gate_passed: Whether every path passed the hard-risk gate, or None.
        evidence: Reconciled artifact references backing the row.
        limitations: Sample limits and missing inputs stated with the row.
    """

    finding_id: str
    evidence_class: str
    design_sha256: str
    metric: str
    status: str
    estimate: float | None
    lower: float | None
    upper: float | None
    p_value: float | None
    adjusted_p_value: float | None
    expected_units: int | None
    observed_units: int | None
    hard_gate_passed: bool | None
    evidence: tuple[EvidenceReference, ...]
    limitations: tuple[str, ...]


def _finite_or_none(value: float | None) -> bool:
    """Return whether an optional number is absent or finite.

    Args:
        value: Optional numeric value.

    Returns:
        True when the value is None or finite.
    """
    return value is None or math.isfinite(value)


def _check_evidence(finding: ResearchFinding, out: list[str]) -> None:
    """Record violations for the evidence references of one finding.

    Args:
        finding: Finding whose evidence is checked.
        out: Violation list to append to.
    """
    if not finding.evidence:
        out.append(f"{finding.finding_id}: no evidence is linked")
    for reference in finding.evidence:
        if not _SHA256.match(reference.sha256):
            out.append(f"{finding.finding_id}: evidence digest is not SHA-256")
        if not reference.reconciled:
            out.append(
                f"{finding.finding_id}: evidence {reference.artifact_kind} is not reconciled"
            )
        if reference.reconciled and not (reference.reconciliation_id or "").strip():
            out.append(f"{finding.finding_id}: reconciled evidence lacks a reconciliation id")
    if not finding.limitations or not all(item.strip() for item in finding.limitations):
        out.append(f"{finding.finding_id}: sample limitations must be stated")


def _check_numbers(finding: ResearchFinding, out: list[str]) -> None:
    """Record violations for numeric fields and interval ordering.

    Args:
        finding: Finding whose numbers are checked.
        out: Violation list to append to.
    """
    for name, value in (
        ("estimate", finding.estimate),
        ("lower", finding.lower),
        ("upper", finding.upper),
        ("p_value", finding.p_value),
        ("adjusted_p_value", finding.adjusted_p_value),
    ):
        if not _finite_or_none(value):
            out.append(f"{finding.finding_id}: {name} must be finite when present")
    for name, value in (
        ("p_value", finding.p_value),
        ("adjusted_p_value", finding.adjusted_p_value),
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            out.append(f"{finding.finding_id}: {name} must lie in [0, 1]")
    if finding.lower is not None and finding.upper is not None and finding.lower > finding.upper:
        out.append(f"{finding.finding_id}: interval lower bound exceeds upper bound")
    if (
        finding.estimate is not None
        and finding.lower is not None
        and finding.upper is not None
        and not finding.lower <= finding.estimate <= finding.upper
    ):
        out.append(f"{finding.finding_id}: estimate lies outside its interval")
    if (
        finding.expected_units is not None
        and finding.observed_units is not None
        and not 0 <= finding.observed_units <= finding.expected_units
    ):
        out.append(f"{finding.finding_id}: observed units outside the expected denominator")


def _check_economic(finding: ResearchFinding, design: ValidatedDesign, out: list[str]) -> None:
    """Record violations for an economic finding under the declared design.

    Args:
        finding: Economic finding to check.
        design: Frozen design that defines metrics, denominator, and alpha.
        out: Violation list to append to.
    """
    declared = {design.primary_metric, *design.secondary_metrics}
    if finding.metric not in declared:
        out.append(
            f"{finding.finding_id}: metric {finding.metric!r} was not declared in the design"
        )
    if finding.status not in ECONOMIC_STATUSES:
        out.append(f"{finding.finding_id}: status {finding.status!r} is not an economic status")
    if finding.expected_units != len(design.seeds):
        out.append(f"{finding.finding_id}: expected units must equal the declared seed count")
    if finding.observed_units is None:
        out.append(f"{finding.finding_id}: observed units are required for economic findings")
    complete = (
        finding.expected_units is not None and finding.observed_units == finding.expected_units
    )
    if finding.status in {"positive", "negative", "null"} and not complete:
        out.append(f"{finding.finding_id}: a partial denominator must be reported as incomplete")
    if finding.status == "positive":
        decisive = (
            finding.adjusted_p_value if finding.adjusted_p_value is not None else finding.p_value
        )
        if finding.hard_gate_passed is not True:
            out.append(f"{finding.finding_id}: positive claims need every path to pass the gate")
        if decisive is None or decisive > design.alpha:
            out.append(f"{finding.finding_id}: positive claims need p-value at or below alpha")
        if finding.lower is None or finding.lower <= 0.0:
            out.append(
                f"{finding.finding_id}: positive claims need an interval lower bound above zero"
            )
        if not complete:
            out.append(f"{finding.finding_id}: positive claims need the complete denominator")


def _check_throughput(finding: ResearchFinding, design: ValidatedDesign, out: list[str]) -> None:
    """Record violations for an engineering-throughput finding.

    Args:
        finding: Throughput finding to check.
        design: Frozen design whose economic metrics must not be relabelled.
        out: Violation list to append to.
    """
    declared = {design.primary_metric, *design.secondary_metrics}
    if finding.metric not in THROUGHPUT_METRICS:
        out.append(f"{finding.finding_id}: {finding.metric!r} is not a throughput metric")
    if finding.metric in declared:
        out.append(f"{finding.finding_id}: economic metric cannot be reported as throughput")
    if finding.status not in THROUGHPUT_STATUSES:
        out.append(f"{finding.finding_id}: status {finding.status!r} is not a throughput status")
    if (
        finding.p_value is not None
        or finding.adjusted_p_value is not None
        or finding.hard_gate_passed is not None
    ):
        out.append(f"{finding.finding_id}: throughput rows cannot carry economic test fields")


def validate_findings(
    findings: Iterable[ResearchFinding], design: ValidatedDesign
) -> tuple[ResearchFinding, ...]:
    """Validate findings against one frozen design and return them unchanged.

    Args:
        findings: Claim rows to validate.
        design: Frozen design that every economic finding must cite.

    Returns:
        Findings as a tuple, in input order.

    Raises:
        FindingValidationError: When any row or cross-row rule fails.
    """
    rows = tuple(findings)
    out: list[str] = []
    seen_ids: set[str] = set()
    evidence_by_class: dict[str, set[str]] = {ECONOMIC: set(), ENGINEERING_THROUGHPUT: set()}
    for finding in rows:
        if not finding.finding_id.strip():
            out.append("finding_id must be non-empty")
        if finding.finding_id in seen_ids:
            out.append(f"{finding.finding_id}: duplicate finding_id")
        seen_ids.add(finding.finding_id)
        if finding.design_sha256 != design.design_sha256:
            out.append(f"{finding.finding_id}: does not cite the frozen design digest")
        if finding.evidence_class not in EVIDENCE_CLASSES:
            out.append(f"{finding.finding_id}: unknown evidence class {finding.evidence_class!r}")
            continue
        _check_evidence(finding, out)
        _check_numbers(finding, out)
        if finding.evidence_class == ECONOMIC:
            _check_economic(finding, design, out)
        else:
            _check_throughput(finding, design, out)
        evidence_by_class[finding.evidence_class].update(ref.sha256 for ref in finding.evidence)
    shared = evidence_by_class[ECONOMIC] & evidence_by_class[ENGINEERING_THROUGHPUT]
    if shared:
        out.append("an evidence artifact backs both economic and throughput findings")
    if out:
        raise FindingValidationError(out)
    return rows


def partition_findings(
    findings: Iterable[ResearchFinding],
) -> Mapping[str, tuple[ResearchFinding, ...]]:
    """Split findings into economic and engineering-throughput groups.

    Args:
        findings: Claim rows, already validated.

    Returns:
        Mapping from evidence class to its rows, in input order.
    """
    groups: dict[str, list[ResearchFinding]] = {name: [] for name in EVIDENCE_CLASSES}
    for finding in findings:
        groups[finding.evidence_class].append(finding)
    return {name: tuple(rows) for name, rows in groups.items()}


__all__ = [
    "ECONOMIC",
    "ENGINEERING_THROUGHPUT",
    "EVIDENCE_CLASSES",
    "EvidenceReference",
    "FindingValidationError",
    "ResearchFinding",
    "partition_findings",
    "validate_findings",
]
