"""Typed records of the evidence index, its label rules and its reference checks.

The index is a closed graph. Every reference between questions, sources, methods,
runs, findings, claims and outputs must name a declared entity; a dangling
reference refuses the build. A run's label is derived from its recorded engineering
status and scientific outcome, never copied from the caller. A claim is supported
only when every linked finding passed the frozen-design validator, and the text of
an unsupported claim is withheld from the index and the report.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from experiments.registry.queries import Table
from experiments.registry.schema import NOT_EVALUATED

INDEX_SCHEMA: Final = "qrl.evidence_index.v1"
LABEL_BENCHMARK: Final = "benchmark"
LABEL_PILOT: Final = "pilot"
LABEL_FULL_RUN: Final = "full_scientific_run"
LABEL_INVALID: Final = "invalid"
LABEL_INCOMPLETE: Final = "incomplete"
LABELS: Final[tuple[str, ...]] = (
    LABEL_BENCHMARK,
    LABEL_PILOT,
    LABEL_FULL_RUN,
    LABEL_INVALID,
    LABEL_INCOMPLETE,
)
PURPOSES: Final[tuple[str, ...]] = (LABEL_BENCHMARK, LABEL_PILOT, LABEL_FULL_RUN)
SOURCE_KINDS: Final[frozenset[str]] = frozenset(
    {"config", "code", "data", "design", "protocol", "documentation", "view"}
)
PLACEHOLDER: Final = "not_available"
CLAIM_SUPPORTED: Final = "supported"
CLAIM_UNSUPPORTED: Final = "unsupported"
QUESTION_SUPPORTED: Final = "supported_claim"
QUESTION_REPORTED: Final = "open_with_reported_rows"
QUESTION_PLACEHOLDER: Final = "open_placeholder"


class EvidenceIndexError(ValueError):
    """A manifest, source, reference or reconciliation check failed; no bundle is written."""

    def __init__(self, violations: Iterable[str]) -> None:
        """Store every violation found in one pass.

        Args:
            violations: Human-readable violations in discovery order.
        """
        self.violations: tuple[str, ...] = tuple(violations)
        super().__init__("evidence index refused: " + "; ".join(self.violations))


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hexadecimal digest of bytes.

    Args:
        data: Exact bytes.

    Returns:
        Hexadecimal digest.
    """
    return hashlib.sha256(data).hexdigest()


def dump_json(value: Any) -> bytes:
    """Serialize a value as canonical JSON: sorted keys, two-space indent, no NaN.

    Args:
        value: JSON-compatible value.

    Returns:
        UTF-8 bytes ending with a newline.

    Raises:
        ValueError: If the value contains NaN or infinity.
    """
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=True)
    return (text + "\n").encode("utf-8")


def derive_label(*, purpose: str, engineering_status: str, scientific_outcome: str) -> str:
    """Return the evidence label of a run from its recorded status and purpose.

    An invalid evaluation is always ``invalid``. A run that did not succeed, or
    whose outcome is not evaluated or incomplete, is always ``incomplete``. Any
    other run keeps its declared purpose. A full scientific run still needs a
    validated frozen design; that check belongs to the builder.

    Args:
        purpose: Declared purpose, one of ``PURPOSES``.
        engineering_status: Registry engineering status.
        scientific_outcome: Registry scientific outcome.

    Returns:
        One of ``LABELS``.
    """
    if scientific_outcome == "invalid":
        return LABEL_INVALID
    if engineering_status != "succeeded" or scientific_outcome in {NOT_EVALUATED, "incomplete"}:
        return LABEL_INCOMPLETE
    return purpose


@dataclass(frozen=True)
class Source:
    """One input file, identified by its SHA-256 at build time.

    Attributes:
        source_id: Identifier used by every reference.
        kind: One of ``SOURCE_KINDS``.
        path: Repository-relative POSIX path.
        sha256: Digest of the exact file bytes.
        size_bytes: File size in bytes.
    """

    source_id: str
    kind: str
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class Question:
    """A research question, with the sources that define it.

    Attributes:
        question_id: Identifier.
        text: Question text as declared.
        source_ids: Sources that state or constrain the question.
    """

    question_id: str
    text: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Method:
    """A method description, with the sources that define it.

    Attributes:
        method_id: Identifier.
        description: Method statement.
        source_ids: Sources that define the method.
    """

    method_id: str
    description: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Run:
    """One registered run attempt, with its derived evidence label.

    Attributes:
        run_id: Identifier used by canonical view rows.
        purpose: Declared purpose, one of ``PURPOSES``.
        label: Derived evidence label, one of ``LABELS``.
        engineering_status: Registry engineering status.
        scientific_outcome: Registry scientific outcome.
        evaluation_id: Evaluation identifier, or None when not evaluated.
        design_sha256: Frozen design digest the run was registered under, or None.
        method_id: Method reference.
        source_ids: Sources that describe the run.
    """

    run_id: str
    purpose: str
    label: str
    engineering_status: str
    scientific_outcome: str
    evaluation_id: str | None
    design_sha256: str | None
    method_id: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class FindingStatus:
    """Validator outcome of one finding under the frozen design.

    Attributes:
        finding_id: Finding identifier.
        validated: Whether the finding passed the per-row and whole-set validator.
        violations: Violations recorded for this finding; empty when validated.
    """

    finding_id: str
    validated: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class Claim:
    """A claim linked to one question and to validated findings.

    Attributes:
        claim_id: Identifier.
        question_id: Question the claim answers.
        status: ``supported`` only when every linked finding validated.
        text: Claim text when supported; None when withheld.
        finding_ids: Linked findings.
        reason: Why the claim has its status.
    """

    claim_id: str
    question_id: str
    status: str
    text: str | None
    finding_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class OutputRecord:
    """A generated table or figure, with its source hash and regeneration command.

    Attributes:
        output_id: Identifier.
        kind: ``table`` or ``figure``.
        title: Title as declared.
        view_id: Canonical view the output was built from.
        source_sha256: Digest of the view bytes and the output specification.
        regeneration_command: Command that regenerates the whole bundle.
        reported_rows: Rows with every requested value present.
        missing_value_rows: Rows whose requested value is missing.
        withheld_rows: Rows of invalid or incomplete runs; the row is kept, its values are not.
        placeholder_rows: Expected runs with no canonical row.
        question_ids: Questions the output informs.
        method_id: Method reference.
        files: Relative path and SHA-256 of each generated file.
    """

    output_id: str
    kind: str
    title: str
    view_id: str
    source_sha256: str
    regeneration_command: str
    reported_rows: int
    missing_value_rows: int
    withheld_rows: int
    placeholder_rows: int
    question_ids: tuple[str, ...]
    method_id: str
    files: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Reference:
    """One directed edge between two declared entities.

    Attributes:
        origin_kind: Kind of the referring entity.
        origin_id: Identifier of the referring entity.
        target_kind: Kind of the referenced entity.
        target_id: Identifier of the referenced entity.
    """

    origin_kind: str
    origin_id: str
    target_kind: str
    target_id: str


@dataclass(frozen=True)
class EvidenceIndex:
    """The complete machine-generated index of one manifest.

    Attributes:
        manifest_sha256: Digest of the manifest bytes.
        protocol: Protocol file path, digest and exposed-window boundaries recorded, or None.
        sources: Registered sources.
        questions: Research questions.
        methods: Methods.
        runs: Registered runs with derived labels.
        findings: Validator outcome per finding.
        claims: Claims with their status.
        outputs: Generated tables and figures.
        references: Every resolved edge, sorted.
        checks: Name and outcome of each check that ran.
    """

    manifest_sha256: str
    protocol: Mapping[str, Any] | None
    sources: tuple[Source, ...]
    questions: tuple[Question, ...]
    methods: tuple[Method, ...]
    runs: tuple[Run, ...]
    findings: tuple[FindingStatus, ...]
    claims: tuple[Claim, ...]
    outputs: tuple[OutputRecord, ...]
    references: tuple[Reference, ...]
    checks: Mapping[str, str] = field(default_factory=dict)

    def question_status(self) -> dict[str, str]:
        """Return the status of each question from its claims and outputs.

        Returns:
            Mapping from question identifier to one of the question status constants.
        """
        supported = {claim.question_id for claim in self.claims if claim.status == CLAIM_SUPPORTED}
        reported: set[str] = set()
        for output in self.outputs:
            if output.reported_rows > 0:
                reported.update(output.question_ids)
        status: dict[str, str] = {}
        for question in self.questions:
            if question.question_id in supported:
                status[question.question_id] = QUESTION_SUPPORTED
            elif question.question_id in reported:
                status[question.question_id] = QUESTION_REPORTED
            else:
                status[question.question_id] = QUESTION_PLACEHOLDER
        return status

    def to_document(self) -> dict[str, Any]:
        """Return the index as a JSON-compatible document with no timestamps.

        Returns:
            Document with sorted sections, ready for ``dump_json``.
        """
        label_counts = {label: 0 for label in LABELS}
        for run in self.runs:
            label_counts[run.label] += 1
        claim_counts = {CLAIM_SUPPORTED: 0, CLAIM_UNSUPPORTED: 0}
        for claim in self.claims:
            claim_counts[claim.status] += 1
        return {
            "schema": INDEX_SCHEMA,
            "manifest_sha256": self.manifest_sha256,
            "protocol": dict(self.protocol) if self.protocol is not None else None,
            "checks": dict(sorted(self.checks.items())),
            "summary": {
                "runs_by_label": label_counts,
                "claims_by_status": claim_counts,
                "questions_by_status": dict(sorted(self.question_status().items())),
                "outputs": len(self.outputs),
                "placeholder_rows": sum(output.placeholder_rows for output in self.outputs),
                "missing_value_rows": sum(output.missing_value_rows for output in self.outputs),
                "withheld_rows": sum(output.withheld_rows for output in self.outputs),
            },
            "sources": [
                {
                    "id": source.source_id,
                    "kind": source.kind,
                    "path": source.path,
                    "sha256": source.sha256,
                    "size_bytes": source.size_bytes,
                }
                for source in self.sources
            ],
            "questions": [
                {"id": item.question_id, "text": item.text, "sources": list(item.source_ids)}
                for item in self.questions
            ],
            "methods": [
                {
                    "id": item.method_id,
                    "description": item.description,
                    "sources": list(item.source_ids),
                }
                for item in self.methods
            ],
            "runs": [
                {
                    "id": run.run_id,
                    "label": run.label,
                    "purpose": run.purpose,
                    "engineering_status": run.engineering_status,
                    "scientific_outcome": run.scientific_outcome,
                    "evaluation_id": run.evaluation_id,
                    "design_sha256": run.design_sha256,
                    "method": run.method_id,
                    "sources": list(run.source_ids),
                }
                for run in self.runs
            ],
            "findings": [
                {
                    "id": item.finding_id,
                    "validated": item.validated,
                    "violations": list(item.violations),
                }
                for item in self.findings
            ],
            "claims": [
                {
                    "id": claim.claim_id,
                    "question": claim.question_id,
                    "status": claim.status,
                    "text": claim.text,
                    "findings": list(claim.finding_ids),
                    "reason": claim.reason,
                }
                for claim in self.claims
            ],
            "outputs": [
                {
                    "id": output.output_id,
                    "kind": output.kind,
                    "title": output.title,
                    "view": output.view_id,
                    "source_sha256": output.source_sha256,
                    "regeneration_command": output.regeneration_command,
                    "reported_rows": output.reported_rows,
                    "missing_value_rows": output.missing_value_rows,
                    "withheld_rows": output.withheld_rows,
                    "placeholder_rows": output.placeholder_rows,
                    "questions": list(output.question_ids),
                    "method": output.method_id,
                    "files": [{"path": path, "sha256": digest} for path, digest in output.files],
                }
                for output in self.outputs
            ],
            "references": [
                {
                    "from": f"{ref.origin_kind}:{ref.origin_id}",
                    "to": f"{ref.target_kind}:{ref.target_id}",
                }
                for ref in self.references
            ],
        }


def dangling_references(
    references: Iterable[Reference], declared: Mapping[str, Collection[str]]
) -> list[str]:
    """Return one violation per reference whose target is not declared.

    Args:
        references: Edges to resolve.
        declared: Declared identifiers keyed by entity kind.

    Returns:
        Violation messages in input order; empty when every edge resolves.
    """
    violations: list[str] = []
    for ref in references:
        targets = declared.get(ref.target_kind, ())
        if ref.target_id not in targets:
            violations.append(
                f"dangling reference: {ref.origin_kind} {ref.origin_id} names "
                f"undeclared {ref.target_kind} {ref.target_id!r}"
            )
    return violations


@dataclass(frozen=True)
class OutputSpec:
    """A table or figure request, read from the manifest.

    Attributes:
        output_id: Identifier.
        kind: ``table`` or ``figure``.
        title: Title.
        view_id: Canonical view to build from.
        columns: Requested value columns; figures take one, or three (value, lower, upper).
        expected_runs: Runs that must appear, each with a placeholder when absent.
        question_ids: Questions the output informs.
        method_id: Method reference.
    """

    output_id: str
    kind: str
    title: str
    view_id: str
    columns: tuple[str, ...]
    expected_runs: tuple[str, ...]
    question_ids: tuple[str, ...]
    method_id: str

    def document(self) -> dict[str, Any]:
        """Return the specification as a canonical JSON value.

        Returns:
            Specification mapping.
        """
        return {
            "kind": self.kind,
            "title": self.title,
            "view": self.view_id,
            "columns": list(self.columns),
            "expected_runs": list(self.expected_runs),
            "questions": list(self.question_ids),
            "method": self.method_id,
        }


@dataclass(frozen=True)
class BuiltOutput:
    """One generated output and its rendered files.

    Attributes:
        record: Index record of the output.
        table: Table the files were rendered from.
        files: Relative path and bytes of each generated file.
    """

    record: OutputRecord
    table: Table
    files: tuple[tuple[str, bytes], ...]
