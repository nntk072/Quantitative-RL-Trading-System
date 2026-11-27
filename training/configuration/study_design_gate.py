"""Gate a frozen study design, its data-use log and its findings in one call.

Research tools call ``gate_study_design`` before they write a design, a selection log
or a findings table. The function reads the design record from the path the caller
passes, takes the exposed report window and the protocol digest from the frozen
prospective protocol, and runs ``validate_study_design``, ``build_selection_log`` and
``validate_findings``. It fails closed with the validators' own exceptions. It reads
no market data and no run output.

Where design records are stored is a caller decision and is not fixed here.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import yaml

from evaluation.metrics.study_design import (
    EXPOSED_ROLE,
    DataUseEvent,
    DateWindow,
    SelectionLog,
    ValidatedDesign,
    build_selection_log,
    validate_study_design,
)
from evaluation.metrics.study_findings import ResearchFinding, validate_findings
from training.configuration.research_protocol import (
    load_research_protocol,
    research_protocol_sha256,
)

PROTOCOL_PATH: Final = (
    Path(__file__).resolve().parents[2] / "config/research/prospective_research_protocol.yaml"
)


@dataclass(frozen=True)
class DesignGate:
    """Outcome of gating one design, its data uses and its findings.

    Attributes:
        design: Validated pre-registration record.
        selection_log: Data-use log with the exposed period excluded from selection.
        findings: Findings validated against the design, in input order.
        protocol_sha256: Digest of the frozen protocol that the design cites.
    """

    design: ValidatedDesign
    selection_log: SelectionLog
    findings: tuple[ResearchFinding, ...]
    protocol_sha256: str


def exposed_window_from_protocol(protocol: Mapping[str, Any]) -> DateWindow:
    """Return the exposed report window of a validated protocol.

    Only the calendar boundaries are read; no data is loaded.

    Args:
        protocol: Protocol mapping already validated by ``load_research_protocol``.

    Returns:
        Inclusive window with role ``exposed_report_only``.
    """
    exposed = protocol["periods"]["exposed_report_only"]
    return DateWindow(
        EXPOSED_ROLE,
        date.fromisoformat(str(exposed["start"])),
        date.fromisoformat(str(exposed["end_inclusive"])),
    )


def read_design_record(path: Path) -> dict[str, Any]:
    """Parse a design record from JSON or YAML.

    Args:
        path: Record path; the suffix selects the parser.

    Returns:
        Parsed mapping, with dates as declared in the record.

    Raises:
        ValueError: When the suffix is unsupported or the root is not a mapping.
    """
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        document: Any = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        document = yaml.safe_load(text)
    else:
        raise ValueError(f"design record must be .json, .yaml or .yml: {path}")
    if not isinstance(document, dict):
        raise ValueError(f"design record root must be a mapping: {path}")
    return document


def gate_study_design(
    design_path: Path,
    *,
    known_study_ids: Collection[str],
    data_use_events: Iterable[DataUseEvent] = (),
    findings: Iterable[ResearchFinding] = (),
    protocol_path: Path = PROTOCOL_PATH,
) -> DesignGate:
    """Validate a design record, its data uses and its findings against the frozen protocol.

    Args:
        design_path: Design record to validate; the caller chooses where it lives.
        known_study_ids: Catalog study identifiers the record may name. Required, so an
            unknown study fails closed.
        data_use_events: Declared data uses of the pipeline, in the order performed.
        findings: Claim rows that must cite this design and reconciled evidence.
        protocol_path: Frozen prospective protocol that supplies the exposed window and
            the protocol digest the design must cite.

    Returns:
        Gate result with the validated design, selection log and findings.

    Raises:
        DesignValidationError: When the design record fails a structural or claim rule.
        LockedWindowSelectionError: When a selection-purpose use overlaps the exposed period.
        FindingValidationError: When a finding does not cite this design or its evidence.
    """
    protocol = load_research_protocol(protocol_path)
    window = exposed_window_from_protocol(protocol)
    protocol_digest = research_protocol_sha256(protocol)
    design = validate_study_design(
        read_design_record(design_path),
        exposed_window=window,
        known_study_ids=known_study_ids,
        expected_protocol_sha256=protocol_digest,
    )
    selection_log = build_selection_log(data_use_events, exposed_window=window)
    checked = validate_findings(findings, design)
    return DesignGate(
        design=design,
        selection_log=selection_log,
        findings=checked,
        protocol_sha256=protocol_digest,
    )


__all__ = [
    "PROTOCOL_PATH",
    "DesignGate",
    "exposed_window_from_protocol",
    "gate_study_design",
    "read_design_record",
]
