"""Build the evidence bundle from one manifest, entirely in memory.

``build_bundle`` reads a ``qrl.evidence_manifest.v1`` document, hashes every
source it names, validates findings against the frozen design and the protocol's
exposed-window boundaries, builds tables and figures from canonical view rows, and
returns every generated file as bytes. Nothing is written until ``write_bundle``.
Generation is deterministic: the same manifest and source bytes give the same bytes.

Any violation (dangling reference, undeclared run, duplicate row, evaluation
mismatch, invalid manifest value) refuses the whole bundle. A finding that fails
the validator does not refuse the bundle; it makes the claims that cite it
unsupported, and an unsupported claim's text is withheld.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import yaml
from omegaconf.errors import OmegaConfBaseException

from artifacts.atomic import write_bytes_atomic
from evaluation.metrics.study_design import (
    DateWindow,
    DesignValidationError,
    ValidatedDesign,
    validate_study_design,
)
from evaluation.metrics.study_findings import (
    EvidenceReference,
    FindingValidationError,
    ResearchFinding,
    validate_findings,
)
from experiments.registry.queries import Table
from experiments.registry.schema import ENGINEERING_STATUSES, SCIENTIFIC_OUTCOMES, VALIDITY_STATES
from training.configuration.research_protocol import load_research_protocol

from .model import (
    CLAIM_SUPPORTED,
    CLAIM_UNSUPPORTED,
    LABEL_FULL_RUN,
    LABEL_INCOMPLETE,
    LABEL_INVALID,
    PLACEHOLDER,
    PURPOSES,
    SOURCE_KINDS,
    BuiltOutput,
    Claim,
    EvidenceIndex,
    EvidenceIndexError,
    FindingStatus,
    Method,
    OutputRecord,
    OutputSpec,
    Question,
    Reference,
    Run,
    Source,
    dangling_references,
    derive_label,
    dump_json,
    sha256_bytes,
)
from .render import render_files, render_report

MANIFEST_SCHEMA: Final = "qrl.evidence_manifest.v1"
_ID: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_EXPOSED_ROLE: Final = "exposed_report_only"
WITHHELD_LABELS: Final[frozenset[str]] = frozenset({LABEL_INVALID, LABEL_INCOMPLETE})


@dataclass(frozen=True)
class _View:
    """Canonical view rows loaded from one view source.

    Attributes:
        view_id: Identifier.
        source_id: Source the rows were read from.
        sha256: Digest of the view bytes.
        rows: Records, one per canonical row.
    """

    view_id: str
    source_id: str
    sha256: str
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _Bundle:
    """Validated inputs needed to render the index and the report.

    Attributes:
        index: Index without its report and output files filled in.
        built: Generated outputs.
    """

    index: EvidenceIndex
    built: tuple[BuiltOutput, ...]


def _check_id(value: Any, where: str, out: list[str]) -> str | None:
    """Return a valid identifier or record a violation.

    Args:
        value: Candidate identifier.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The identifier, or None when invalid.
    """
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        out.append(f"{where}: identifier must match {_ID.pattern}")
        return None
    return value


def _text(value: Any, where: str, out: list[str]) -> str | None:
    """Return a non-empty string or record a violation.

    Args:
        value: Candidate text.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The text, or None when empty or not a string.
    """
    if not isinstance(value, str) or not value.strip():
        out.append(f"{where}: must be a non-empty string")
        return None
    return value


def _mapping(value: Any, where: str, out: list[str]) -> Mapping[str, Any] | None:
    """Return a mapping or record a violation.

    Args:
        value: Candidate mapping.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The mapping, or None.
    """
    if not isinstance(value, Mapping):
        out.append(f"{where}: must be an object")
        return None
    return value


def _entries(value: Any, where: str, out: list[str]) -> list[Mapping[str, Any]]:
    """Return a list of objects or record a violation.

    Args:
        value: Candidate list; a missing section is an empty list.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The objects that are mappings.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        out.append(f"{where}: must be a list")
        return []
    items: list[Mapping[str, Any]] = []
    for index, entry in enumerate(value):
        item = _mapping(entry, f"{where}[{index}]", out)
        if item is not None:
            items.append(item)
    return items


def _strings(value: Any, where: str, out: list[str]) -> tuple[str, ...]:
    """Return a list of strings or record a violation.

    Args:
        value: Candidate list; missing is empty.
        where: Location, for messages.
        out: Violation list.

    Returns:
        Strings in input order.
    """
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        out.append(f"{where}: must be a list of strings")
        return ()
    return tuple(value)


def _number(value: Any, where: str, out: list[str]) -> float | None:
    """Return a finite number, None when absent, or record a violation.

    Args:
        value: Candidate number.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The number as a float, or None.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        out.append(f"{where}: must be a number or null")
        return None
    return float(value)


def _unique(ids: Sequence[str | None], kind: str, out: list[str]) -> None:
    """Record a violation for every repeated identifier of one entity kind.

    Args:
        ids: Identifiers, None for invalid entries that were already reported.
        kind: Entity kind, for messages.
        out: Violation list.
    """
    seen: set[str] = set()
    for item in ids:
        if item is None:
            continue
        if item in seen:
            out.append(f"duplicate {kind} identifier {item!r}")
        seen.add(item)


def _resolve_inside(root: Path, value: Any, where: str, out: list[str]) -> Path | None:
    """Resolve a repository-relative path that must stay inside the root.

    Args:
        root: Resolved repository root.
        value: Candidate relative path.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The resolved path, or None when it is absolute, escapes the root or is not a string.
    """
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        out.append(f"{where}: path must be a non-empty repository-relative string")
        return None
    candidate = (root / value).resolve()
    if candidate != root and root not in candidate.parents:
        out.append(f"{where}: path escapes the repository root")
        return None
    return candidate


def _load_sources(
    entries: list[Mapping[str, Any]], root: Path, out: list[str]
) -> tuple[dict[str, Source], dict[str, bytes]]:
    """Hash every declared source file.

    Args:
        entries: Manifest source entries.
        root: Resolved repository root.
        out: Violation list.

    Returns:
        Sources keyed by identifier, and their bytes keyed by identifier.
    """
    ids = [_check_id(item.get("id"), f"sources[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "source", out)
    sources: dict[str, Source] = {}
    payloads: dict[str, bytes] = {}
    for index, item in enumerate(entries):
        where = f"sources[{index}]"
        source_id = ids[index]
        kind = item.get("kind")
        if kind not in SOURCE_KINDS:
            out.append(f"{where}: kind must be one of {sorted(SOURCE_KINDS)}")
        resolved = _resolve_inside(root, item.get("path"), where, out)
        if source_id is None or resolved is None or kind not in SOURCE_KINDS:
            continue
        if not resolved.is_file():
            out.append(f"{where}: source file is missing: {item.get('path')}")
            continue
        data = resolved.read_bytes()
        relative = resolved.relative_to(root).as_posix()
        sources[source_id] = Source(source_id, str(kind), relative, sha256_bytes(data), len(data))
        payloads[source_id] = data
    return sources, payloads


def _source_ref(
    value: Any, where: str, sources: Mapping[str, Source], out: list[str]
) -> str | None:
    """Return a source identifier that names a loaded source, or record a dangling reference.

    Args:
        value: Candidate identifier.
        where: Location, for messages.
        sources: Loaded sources.
        out: Violation list.

    Returns:
        The identifier when it resolves, else None.
    """
    if not isinstance(value, str) or value not in sources:
        out.append(f"{where}: dangling reference to undeclared source {value!r}")
        return None
    return value


def _source_refs(
    value: Any, where: str, sources: Mapping[str, Source], out: list[str]
) -> tuple[str, ...]:
    """Return resolved source identifiers from a list.

    Args:
        value: Candidate list of identifiers.
        where: Location, for messages.
        sources: Loaded sources.
        out: Violation list.

    Returns:
        Identifiers that resolved, in input order.
    """
    names = _strings(value, where, out)
    resolved = [_source_ref(name, where, sources, out) for name in names]
    return tuple(name for name in resolved if name is not None)


def _load_protocol(
    raw: Any, sources: Mapping[str, Source], root: Path, out: list[str]
) -> tuple[dict[str, Any] | None, DateWindow | None]:
    """Load the protocol and its exposed-window boundaries; the exposed data is never read.

    Args:
        raw: Manifest ``protocol`` section, a mapping with a ``source`` identifier.
        sources: Loaded sources.
        root: Resolved repository root.
        out: Violation list.

    Returns:
        Recorded protocol facts and the exposed window, or ``(None, None)``.
    """
    if raw is None:
        return None, None
    mapping = _mapping(raw, "protocol", out)
    if mapping is None:
        return None, None
    source_id = _source_ref(mapping.get("source"), "protocol.source", sources, out)
    if source_id is None:
        return None, None
    source = sources[source_id]
    if source.kind != "protocol":
        out.append("protocol.source must name a source of kind protocol")
        return None, None
    try:
        protocol = load_research_protocol(root / source.path)
        block = protocol["periods"][_EXPOSED_ROLE]
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        yaml.YAMLError,
        OmegaConfBaseException,
    ) as exc:
        out.append(f"protocol: {source.path} does not load: {exc}")
        return None, None
    window = DateWindow(
        _EXPOSED_ROLE,
        date.fromisoformat(str(block["start"])),
        date.fromisoformat(str(block["end_inclusive"])),
    )
    facts: dict[str, Any] = {
        "source": source_id,
        "path": source.path,
        "sha256": source.sha256,
        "exposed_report_only": {
            "start": window.start.isoformat(),
            "end_inclusive": window.end.isoformat(),
            "use": "boundary_only; no data read; excluded from selection",
        },
    }
    return facts, window


def _load_design(
    raw: Any,
    sources: Mapping[str, Source],
    payloads: Mapping[str, bytes],
    window: DateWindow | None,
    out: list[str],
) -> ValidatedDesign | None:
    """Validate the frozen design record, or record why none is available.

    Args:
        raw: Manifest ``design`` section, a mapping with a ``source`` identifier.
        sources: Loaded sources.
        payloads: Source bytes.
        window: Exposed window from the protocol.
        out: Violation list.

    Returns:
        The validated design, or None when the manifest declares none.
    """
    if raw is None:
        return None
    mapping = _mapping(raw, "design", out)
    if mapping is None:
        return None
    source_id = _source_ref(mapping.get("source"), "design.source", sources, out)
    if source_id is None:
        return None
    if sources[source_id].kind != "design":
        out.append("design.source must name a source of kind design")
        return None
    if window is None:
        out.append("design needs a protocol source to fix the exposed window")
        return None
    try:
        payload = json.loads(payloads[source_id].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        out.append(f"design source is not valid JSON: {exc}")
        return None
    if not isinstance(payload, dict):
        out.append("design source must hold a JSON object")
        return None
    try:
        return validate_study_design(payload, exposed_window=window)
    except DesignValidationError as exc:
        out.extend(f"design: {item}" for item in exc.violations)
        return None


def _parse_finding(
    item: Mapping[str, Any],
    where: str,
    sources: Mapping[str, Source],
    out: list[str],
) -> ResearchFinding | None:
    """Parse one finding row and check that each evidence digest is a registered source.

    Args:
        item: Manifest finding entry.
        where: Location, for messages.
        sources: Loaded sources.
        out: Violation list.

    Returns:
        The parsed finding, or None when a field is invalid.
    """
    before = len(out)
    finding_id = _text(item.get("finding_id"), f"{where}.finding_id", out)
    evidence: list[EvidenceReference] = []
    digests = {source.sha256 for source in sources.values()}
    for position, entry in enumerate(_entries(item.get("evidence"), f"{where}.evidence", out)):
        digest = entry.get("sha256")
        if not isinstance(digest, str) or digest not in digests:
            out.append(f"{where}.evidence[{position}]: dangling reference to an undeclared digest")
        reconciled = entry.get("reconciled")
        if not isinstance(reconciled, bool):
            out.append(f"{where}.evidence[{position}].reconciled must be a boolean")
            reconciled = False
        reconciliation_id = entry.get("reconciliation_id")
        if reconciliation_id is not None and not isinstance(reconciliation_id, str):
            out.append(f"{where}.evidence[{position}].reconciliation_id must be a string")
        evidence.append(
            EvidenceReference(
                artifact_kind=str(entry.get("artifact_kind", "")),
                sha256=str(digest),
                reconciled=reconciled,
                reconciliation_id=reconciliation_id,
            )
        )
    expected = _optional_int(item.get("expected_units"), f"{where}.expected_units", out)
    observed = _optional_int(item.get("observed_units"), f"{where}.observed_units", out)
    gate = item.get("hard_gate_passed")
    if gate is not None and not isinstance(gate, bool):
        out.append(f"{where}.hard_gate_passed must be a boolean or null")
        gate = None
    design_digest = _text(item.get("design_sha256"), f"{where}.design_sha256", out)
    evidence_class = _text(item.get("evidence_class"), f"{where}.evidence_class", out)
    metric = _text(item.get("metric"), f"{where}.metric", out)
    status = _text(item.get("status"), f"{where}.status", out)
    if len(out) != before or finding_id is None:
        return None
    return ResearchFinding(
        finding_id=finding_id,
        evidence_class=str(evidence_class),
        design_sha256=str(design_digest),
        metric=str(metric),
        status=str(status),
        estimate=_number(item.get("estimate"), f"{where}.estimate", out),
        lower=_number(item.get("lower"), f"{where}.lower", out),
        upper=_number(item.get("upper"), f"{where}.upper", out),
        p_value=_number(item.get("p_value"), f"{where}.p_value", out),
        adjusted_p_value=_number(item.get("adjusted_p_value"), f"{where}.adjusted_p_value", out),
        expected_units=expected,
        observed_units=observed,
        hard_gate_passed=gate,
        evidence=tuple(evidence),
        limitations=_strings(item.get("limitations"), f"{where}.limitations", out),
    )


def _optional_int(value: Any, where: str, out: list[str]) -> int | None:
    """Return a non-negative integer or None, recording a violation otherwise.

    Args:
        value: Candidate integer.
        where: Location, for messages.
        out: Violation list.

    Returns:
        The integer, or None.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        out.append(f"{where}: must be a non-negative integer or null")
        return None
    return value


def _validate_findings(
    findings: Sequence[ResearchFinding],
    design: ValidatedDesign | None,
) -> dict[str, FindingStatus]:
    """Validate each finding alone, then the whole set, and record an outcome per finding.

    Args:
        findings: Parsed findings.
        design: Validated frozen design, or None.

    Returns:
        Outcome keyed by finding identifier.
    """
    if design is None:
        return {
            item.finding_id: FindingStatus(
                item.finding_id, False, ("no validated frozen design record",)
            )
            for item in findings
        }
    outcomes: dict[str, FindingStatus] = {}
    passing: list[ResearchFinding] = []
    for item in findings:
        try:
            validate_findings([item], design)
        except FindingValidationError as exc:
            outcomes[item.finding_id] = FindingStatus(item.finding_id, False, exc.violations)
            continue
        passing.append(item)
        outcomes[item.finding_id] = FindingStatus(item.finding_id, True, ())
    if not passing:
        return outcomes
    try:
        validate_findings(passing, design)
    except FindingValidationError as exc:
        owners = {
            item.finding_id
            for message in exc.violations
            for item in passing
            if message.startswith(f"{item.finding_id}:")
        }
        if not owners:
            owners = {item.finding_id for item in passing}
        for finding_id in owners:
            outcomes[finding_id] = FindingStatus(finding_id, False, exc.violations)
    return outcomes


def _load_questions(
    entries: list[Mapping[str, Any]], sources: Mapping[str, Source], out: list[str]
) -> dict[str, Question]:
    """Load research questions and their source references.

    Args:
        entries: Manifest question entries.
        sources: Loaded sources.
        out: Violation list.

    Returns:
        Questions keyed by identifier.
    """
    questions: dict[str, Question] = {}
    ids = [_check_id(item.get("id"), f"questions[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "question", out)
    for index, item in enumerate(entries):
        where = f"questions[{index}]"
        question_id = ids[index]
        text = _text(item.get("text"), f"{where}.text", out)
        refs = _source_refs(item.get("sources"), f"{where}.sources", sources, out)
        if question_id is not None and text is not None:
            questions[question_id] = Question(question_id, text, refs)
    return questions


def _load_methods(
    entries: list[Mapping[str, Any]], sources: Mapping[str, Source], out: list[str]
) -> dict[str, Method]:
    """Load methods and their source references.

    Args:
        entries: Manifest method entries.
        sources: Loaded sources.
        out: Violation list.

    Returns:
        Methods keyed by identifier.
    """
    methods: dict[str, Method] = {}
    ids = [_check_id(item.get("id"), f"methods[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "method", out)
    for index, item in enumerate(entries):
        where = f"methods[{index}]"
        method_id = ids[index]
        description = _text(item.get("description"), f"{where}.description", out)
        refs = _source_refs(item.get("sources"), f"{where}.sources", sources, out)
        if method_id is not None and description is not None:
            methods[method_id] = Method(method_id, description, refs)
    return methods


def _load_runs(
    entries: list[Mapping[str, Any]],
    methods: Mapping[str, Method],
    sources: Mapping[str, Source],
    design: ValidatedDesign | None,
    out: list[str],
) -> dict[str, Run]:
    """Load registered runs and derive their labels.

    A full scientific run must cite the validated frozen design. An evaluated outcome
    must name its evaluation, and an unevaluated one must not.

    Args:
        entries: Manifest run entries.
        methods: Loaded methods.
        sources: Loaded sources.
        design: Validated design, or None.
        out: Violation list.

    Returns:
        Runs keyed by identifier.
    """
    runs: dict[str, Run] = {}
    ids = [_check_id(item.get("id"), f"runs[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "run", out)
    for index, item in enumerate(entries):
        where = f"runs[{index}]"
        run_id = ids[index]
        purpose = item.get("purpose")
        engineering = item.get("engineering_status")
        outcome = item.get("scientific_outcome")
        evaluation_id = item.get("evaluation_id")
        design_digest = item.get("design_sha256")
        method_id = item.get("method")
        if purpose not in PURPOSES:
            out.append(f"{where}.purpose must be one of {list(PURPOSES)}")
        if engineering not in ENGINEERING_STATUSES:
            out.append(f"{where}.engineering_status must be one of {list(ENGINEERING_STATUSES)}")
        if outcome not in SCIENTIFIC_OUTCOMES:
            out.append(f"{where}.scientific_outcome must be one of {list(SCIENTIFIC_OUTCOMES)}")
        if evaluation_id is not None and not isinstance(evaluation_id, str):
            out.append(f"{where}.evaluation_id must be a string or null")
        if (outcome == "not_evaluated") != (evaluation_id is None):
            out.append(
                f"{where}: an evaluation id is required exactly when the outcome is evaluated"
            )
        if design_digest is not None and not isinstance(design_digest, str):
            out.append(f"{where}.design_sha256 must be a string or null")
        if not isinstance(method_id, str) or method_id not in methods:
            out.append(f"{where}: dangling reference to undeclared method {method_id!r}")
        refs = _source_refs(item.get("sources"), f"{where}.sources", sources, out)
        if purpose == LABEL_FULL_RUN and (design is None or design_digest != design.design_sha256):
            out.append(f"{where}: a full scientific run must cite the validated frozen design")
        if run_id is None or purpose not in PURPOSES or engineering not in ENGINEERING_STATUSES:
            continue
        if outcome not in SCIENTIFIC_OUTCOMES or not isinstance(method_id, str):
            continue
        if method_id not in methods:
            continue
        runs[run_id] = Run(
            run_id=run_id,
            purpose=str(purpose),
            label=derive_label(
                purpose=str(purpose),
                engineering_status=str(engineering),
                scientific_outcome=str(outcome),
            ),
            engineering_status=str(engineering),
            scientific_outcome=str(outcome),
            evaluation_id=evaluation_id if isinstance(evaluation_id, str) else None,
            design_sha256=design_digest if isinstance(design_digest, str) else None,
            method_id=method_id,
            source_ids=refs,
        )
    return runs


def _load_views(
    entries: list[Mapping[str, Any]],
    sources: Mapping[str, Source],
    payloads: Mapping[str, bytes],
    out: list[str],
) -> dict[str, _View]:
    """Read canonical view rows from their view sources.

    Args:
        entries: Manifest view entries.
        sources: Loaded sources.
        payloads: Source bytes.
        out: Violation list.

    Returns:
        Views keyed by identifier.
    """
    views: dict[str, _View] = {}
    ids = [_check_id(item.get("id"), f"views[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "view", out)
    for index, item in enumerate(entries):
        where = f"views[{index}]"
        view_id = ids[index]
        source_id = _source_ref(item.get("source"), f"{where}.source", sources, out)
        if source_id is None or view_id is None:
            continue
        if sources[source_id].kind != "view":
            out.append(f"{where}.source must name a source of kind view")
            continue
        try:
            document = json.loads(payloads[source_id].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            out.append(f"{where}: view is not valid JSON: {exc}")
            continue
        if not isinstance(document, list) or not all(isinstance(row, dict) for row in document):
            out.append(f"{where}: view must be a JSON list of objects")
            continue
        views[view_id] = _View(
            view_id, source_id, sources[source_id].sha256, tuple(dict(row) for row in document)
        )
    return views


def _load_specs(
    tables: list[Mapping[str, Any]],
    figures: list[Mapping[str, Any]],
    views: Mapping[str, _View],
    runs: Mapping[str, Run],
    questions: Mapping[str, Question],
    methods: Mapping[str, Method],
    out: list[str],
) -> list[OutputSpec]:
    """Read table and figure requests and check their references.

    Args:
        tables: Manifest table entries.
        figures: Manifest figure entries.
        views: Loaded views.
        runs: Loaded runs.
        questions: Loaded questions.
        methods: Loaded methods.
        out: Violation list.

    Returns:
        Specifications in manifest order, tables first.
    """
    specs: list[OutputSpec] = []
    raw = [("table", item, i) for i, item in enumerate(tables)]
    raw += [("figure", item, i) for i, item in enumerate(figures)]
    ids = [
        _check_id(item.get("id"), f"{kind}s[{position}].id", out) for kind, item, position in raw
    ]
    _unique(ids, "output", out)
    for (kind, item, position), output_id in zip(raw, ids, strict=True):
        where = f"{kind}s[{position}]"
        title = _text(item.get("title"), f"{where}.title", out)
        view_id = item.get("view")
        if not isinstance(view_id, str) or view_id not in views:
            out.append(f"{where}: dangling reference to undeclared view {view_id!r}")
            continue
        columns = _strings(item.get("columns"), f"{where}.columns", out)
        if not columns:
            out.append(f"{where}.columns must name at least one column")
        if kind == "figure" and len(columns) not in (1, 3):
            out.append(f"{where}.columns must be [value] or [value, lower, upper]")
        expected = _strings(item.get("expected_runs"), f"{where}.expected_runs", out)
        undeclared = [run_id for run_id in expected if run_id not in runs]
        for run_id in undeclared:
            out.append(f"{where}: expected run {run_id!r} is not declared")
        questions_named = _strings(item.get("questions"), f"{where}.questions", out)
        for question_id in questions_named:
            if question_id not in questions:
                out.append(f"{where}: dangling reference to undeclared question {question_id!r}")
        method_id = item.get("method")
        if not isinstance(method_id, str) or method_id not in methods:
            out.append(f"{where}: dangling reference to undeclared method {method_id!r}")
            continue
        if output_id is None or title is None or not columns or undeclared:
            continue
        specs.append(
            OutputSpec(
                output_id=output_id,
                kind=kind,
                title=title,
                view_id=view_id,
                columns=columns,
                expected_runs=expected,
                question_ids=tuple(q for q in questions_named if q in questions),
                method_id=method_id,
            )
        )
    return specs


def _load_claims(
    entries: list[Mapping[str, Any]],
    questions: Mapping[str, Question],
    findings: Mapping[str, FindingStatus],
    out: list[str],
) -> tuple[Claim, ...]:
    """Classify each claim by the validation state of the findings it cites.

    A claim is supported only when it cites at least one finding and every cited
    finding passed the validator. Any other claim is unsupported and its text is
    withheld from the index.

    Args:
        entries: Manifest claim entries.
        questions: Loaded questions.
        findings: Validator outcome per finding identifier.
        out: Violation list.

    Returns:
        Claims in manifest order.
    """
    claims: list[Claim] = []
    ids = [_check_id(item.get("id"), f"claims[{i}].id", out) for i, item in enumerate(entries)]
    _unique(ids, "claim", out)
    for index, item in enumerate(entries):
        where = f"claims[{index}]"
        claim_id = ids[index]
        question_id = item.get("question")
        text = _text(item.get("text"), f"{where}.text", out)
        cited = _strings(item.get("findings"), f"{where}.findings", out)
        if not isinstance(question_id, str) or question_id not in questions:
            out.append(f"{where}: dangling reference to undeclared question {question_id!r}")
            continue
        for finding_id in cited:
            if finding_id not in findings:
                out.append(f"{where}: dangling reference to undeclared finding {finding_id!r}")
        if claim_id is None or text is None:
            continue
        unvalidated = [name for name in cited if name in findings and not findings[name].validated]
        if not cited:
            status, reason, shown = CLAIM_UNSUPPORTED, "no linked finding", None
        elif unvalidated:
            status = CLAIM_UNSUPPORTED
            reason = f"linked findings not validated: {', '.join(sorted(set(unvalidated)))}"
            shown = None
        else:
            status = CLAIM_SUPPORTED
            reason = "every linked finding passed the frozen-design validator"
            shown = text
        claims.append(
            Claim(
                claim_id=claim_id,
                question_id=question_id,
                status=status,
                text=shown,
                finding_ids=cited,
                reason=reason,
            )
        )
    return tuple(claims)


def _build_output(
    spec: OutputSpec,
    view: _View,
    runs: Mapping[str, Run],
    command: str,
    out: list[str],
) -> BuiltOutput | None:
    """Build one table or figure from a canonical view, reconciling every row.

    Each view row must name a declared run, appear once, agree with the run's
    evaluation identifier, keep its validity consistent with its value and keep
    observed units within the expected denominator. Each expected run that has no
    row gets an explicit placeholder; no value is invented.

    Args:
        spec: Output request.
        view: Canonical view.
        runs: Loaded runs.
        command: Regeneration command recorded with the output.
        out: Violation list.

    Returns:
        The generated output, or None when a reconciliation check failed.
    """
    before = len(out)
    rows_by_run: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(view.rows):
        where = f"{view.view_id} row {position}"
        run_id = row.get("run_id")
        if not isinstance(run_id, str) or run_id not in runs:
            out.append(f"{where}: dangling reference to undeclared run {run_id!r}")
            continue
        if run_id in rows_by_run:
            out.append(f"{where}: duplicate canonical row for run {run_id!r}")
            continue
        missing = [column for column in spec.columns if column not in row]
        if missing:
            out.append(f"{where}: view has no column {missing}")
            continue
        if "evaluation_id" in row and row["evaluation_id"] != runs[run_id].evaluation_id:
            out.append(f"{where}: evaluation_id disagrees with run {run_id!r}")
        if "validity" in row and "value" in row:
            _check_validity(row, where, out)
        expected = row.get("expected_units")
        observed = row.get("observed_units")
        if isinstance(expected, int) and isinstance(observed, int) and observed > expected:
            out.append(f"{where}: observed units exceed the expected denominator")
        rows_by_run[run_id] = row
    if len(out) != before:
        return None
    body: list[tuple[Any, ...]] = []
    reported = missing_value = withheld = placeholder = 0
    for run_id in sorted(set(rows_by_run) | set(spec.expected_runs)):
        label = runs[run_id].label
        if run_id not in rows_by_run:
            placeholder += 1
            body.append((run_id, label, "not_available", *([PLACEHOLDER] * len(spec.columns))))
            continue
        if label in WITHHELD_LABELS:
            withheld += 1
            body.append((run_id, label, "withheld", *([PLACEHOLDER] * len(spec.columns))))
            continue
        values = [rows_by_run[run_id][column] for column in spec.columns]
        if any(value is None for value in values):
            missing_value += 1
            status = "missing_value"
        else:
            reported += 1
            status = "reported"
        cells = [PLACEHOLDER if value is None else value for value in values]
        body.append((run_id, label, status, *cells))
    table = Table(columns=("run_id", "label", "status", *spec.columns), rows=tuple(body))
    files = render_files(spec, table)
    source_sha = sha256_bytes(dump_json({"view_sha256": view.sha256, "spec": spec.document()}))
    record = OutputRecord(
        output_id=spec.output_id,
        kind=spec.kind,
        title=spec.title,
        view_id=spec.view_id,
        source_sha256=source_sha,
        regeneration_command=command,
        reported_rows=reported,
        missing_value_rows=missing_value,
        withheld_rows=withheld,
        placeholder_rows=placeholder,
        question_ids=spec.question_ids,
        method_id=spec.method_id,
        files=tuple((path, sha256_bytes(data)) for path, data in files),
    )
    return BuiltOutput(record=record, table=table, files=files)


def _check_validity(row: Mapping[str, Any], where: str, out: list[str]) -> None:
    """Check that a value is present exactly when its validity is ``valid``.

    Args:
        row: Canonical view row carrying ``value`` and ``validity``.
        where: Location, for messages.
        out: Violation list.
    """
    validity = row["validity"]
    if validity not in VALIDITY_STATES:
        out.append(f"{where}: validity {validity!r} is not a registry validity state")
        return
    if (row["value"] is None) == (validity == "valid"):
        out.append(f"{where}: a value is present exactly when validity is 'valid'")


def _edges(
    questions: Mapping[str, Question],
    methods: Mapping[str, Method],
    runs: Mapping[str, Run],
    views: Mapping[str, _View],
    findings: Sequence[ResearchFinding],
    sources_by_digest: Mapping[str, Source],
    claims: Sequence[Claim],
    built: Sequence[BuiltOutput],
) -> list[Reference]:
    """Return every reference edge of the index.

    Args:
        questions: Loaded questions.
        methods: Loaded methods.
        runs: Loaded runs.
        views: Loaded views.
        findings: Parsed findings.
        sources_by_digest: Source by SHA-256.
        claims: Loaded claims.
        built: Generated outputs.

    Returns:
        Edges in construction order.
    """
    edges: list[Reference] = []
    for question in questions.values():
        edges += [
            Reference("question", question.question_id, "source", s) for s in question.source_ids
        ]
    for method in methods.values():
        edges += [Reference("method", method.method_id, "source", s) for s in method.source_ids]
    for run in runs.values():
        edges.append(Reference("run", run.run_id, "method", run.method_id))
        edges += [Reference("run", run.run_id, "source", s) for s in run.source_ids]
    for view in views.values():
        edges.append(Reference("view", view.view_id, "source", view.source_id))
    for finding in findings:
        for evidence in finding.evidence:
            source = sources_by_digest[evidence.sha256]
            edges.append(Reference("finding", finding.finding_id, "source", source.source_id))
    for claim in claims:
        edges.append(Reference("claim", claim.claim_id, "question", claim.question_id))
        edges += [Reference("claim", claim.claim_id, "finding", f) for f in claim.finding_ids]
    for item in built:
        output = item.record
        edges.append(Reference("output", output.output_id, "view", output.view_id))
        edges.append(Reference("output", output.output_id, "method", output.method_id))
        edges += [Reference("output", output.output_id, "question", q) for q in output.question_ids]
    return edges


def build_bundle(manifest_path: Path, *, root: Path, command: str) -> dict[str, bytes]:
    """Build the evidence bundle in memory and return every file as bytes.

    Args:
        manifest_path: Manifest JSON file.
        root: Repository root that every manifest path is relative to.
        command: Exact regeneration command recorded with each output.

    Returns:
        Relative POSIX path and bytes of ``index.json``, ``report.md``, and every table and figure file.

    Raises:
        EvidenceIndexError: With every violation found, when the bundle is refused.
    """
    resolved_root = root.resolve()
    manifest_bytes = manifest_path.read_bytes()
    try:
        document = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceIndexError([f"manifest is not valid JSON: {exc}"]) from exc
    if not isinstance(document, dict) or document.get("schema") != MANIFEST_SCHEMA:
        raise EvidenceIndexError([f"manifest schema must be {MANIFEST_SCHEMA}"])
    out: list[str] = []
    sources, payloads = _load_sources(
        _entries(document.get("sources"), "sources", out), resolved_root, out
    )
    protocol, window = _load_protocol(document.get("protocol"), sources, resolved_root, out)
    design = _load_design(document.get("design"), sources, payloads, window, out)
    parsed = [
        _parse_finding(item, f"findings[{i}]", sources, out)
        for i, item in enumerate(_entries(document.get("findings"), "findings", out))
    ]
    findings = [item for item in parsed if item is not None]
    _unique([item.finding_id for item in findings], "finding", out)
    outcomes = _validate_findings(findings, design)
    questions = _load_questions(_entries(document.get("questions"), "questions", out), sources, out)
    methods = _load_methods(_entries(document.get("methods"), "methods", out), sources, out)
    runs = _load_runs(_entries(document.get("runs"), "runs", out), methods, sources, design, out)
    views = _load_views(_entries(document.get("views"), "views", out), sources, payloads, out)
    specs = _load_specs(
        _entries(document.get("tables"), "tables", out),
        _entries(document.get("figures"), "figures", out),
        views,
        runs,
        questions,
        methods,
        out,
    )
    claims = _load_claims(_entries(document.get("claims"), "claims", out), questions, outcomes, out)
    built: list[BuiltOutput] = []
    for spec in specs:
        item = _build_output(spec, views[spec.view_id], runs, command, out)
        if item is not None:
            built.append(item)
    sources_by_digest = {source.sha256: source for source in sources.values()}
    edges = _edges(questions, methods, runs, views, findings, sources_by_digest, claims, built)
    declared: dict[str, set[str]] = {
        "source": set(sources),
        "question": set(questions),
        "method": set(methods),
        "run": set(runs),
        "view": set(views),
        "finding": {item.finding_id for item in findings},
        "claim": {claim.claim_id for claim in claims},
        "output": {item.record.output_id for item in built},
    }
    out.extend(dangling_references(edges, declared))
    if out:
        raise EvidenceIndexError(out)
    checks = _checks(protocol, design, outcomes)
    index = EvidenceIndex(
        manifest_sha256=sha256_bytes(manifest_bytes),
        protocol=protocol,
        sources=tuple(sorted(sources.values(), key=lambda item: item.source_id)),
        questions=tuple(sorted(questions.values(), key=lambda item: item.question_id)),
        methods=tuple(sorted(methods.values(), key=lambda item: item.method_id)),
        runs=tuple(sorted(runs.values(), key=lambda item: item.run_id)),
        findings=tuple(sorted(outcomes.values(), key=lambda item: item.finding_id)),
        claims=claims,
        outputs=tuple(item.record for item in built),
        references=tuple(sorted(set(edges), key=_edge_key)),
        checks=checks,
    )
    files: dict[str, bytes] = {}
    for item in built:
        files.update(item.files)
    files["report.md"] = render_report(index, built)
    files["index.json"] = dump_json(index.to_document())
    return files


def _edge_key(ref: Reference) -> tuple[str, str, str, str]:
    """Return the sort key of one reference edge.

    Args:
        ref: Reference edge.

    Returns:
        Tuple of origin kind, origin id, target kind and target id.
    """
    return (ref.origin_kind, ref.origin_id, ref.target_kind, ref.target_id)


def _checks(
    protocol: Mapping[str, Any] | None,
    design: ValidatedDesign | None,
    outcomes: Mapping[str, FindingStatus],
) -> dict[str, str]:
    """Return the outcome of each check that the build ran.

    A violation refuses the build, so every check that reaches this point either
    passed or recorded an explicit state (not provided, or unvalidated findings).

    Args:
        protocol: Protocol facts, or None.
        design: Validated design, or None.
        outcomes: Validator outcome per finding.

    Returns:
        Check name to outcome.
    """
    all_validated = all(item.validated for item in outcomes.values())
    return {
        "source_hashes": "passed",
        "protocol": "passed" if protocol is not None else "not_provided",
        "design_validation": "passed" if design is not None else "not_provided",
        "finding_validation": "passed" if all_validated else "unvalidated_findings_recorded",
        "references": "passed",
        "reconciliation": "passed",
        "missingness": "passed",
    }


def write_bundle(files: Mapping[str, bytes], out_dir: Path) -> None:
    """Write every bundle file atomically under the output directory.

    Args:
        files: Relative POSIX path and bytes.
        out_dir: Output directory, created when absent.
    """
    for relative, data in sorted(files.items()):
        path = out_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, data)


def compare_bundle(files: Mapping[str, bytes], out_dir: Path) -> list[str]:
    """Compare regenerated bytes with an existing bundle directory.

    Args:
        files: Regenerated relative POSIX path and bytes.
        out_dir: Existing bundle directory.

    Returns:
        One message per missing or differing file; empty when identical.
    """
    differences: list[str] = []
    for relative, data in sorted(files.items()):
        path = out_dir / relative
        if not path.is_file():
            differences.append(f"missing: {relative}")
        elif path.read_bytes() != data:
            differences.append(f"differs: {relative}")
    return differences


__all__ = ["MANIFEST_SCHEMA", "build_bundle", "compare_bundle", "write_bundle"]
