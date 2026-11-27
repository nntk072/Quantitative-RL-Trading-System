"""Gate a frozen study design, its data-use log and its findings in one call.

Research tools call ``gate_study_design`` before they write a design, a selection log
or a findings table. The function reads the design record from the path the caller
passes, takes the exposed report window and the protocol digest from the frozen
prospective protocol, and runs ``validate_study_design``, ``build_selection_log`` and
``validate_findings``. It fails closed with the validators' own exceptions. It reads
no market data and no run output.

``python -m training.configuration.study_design_gate`` is the command-line entry point. It
exits with status 2 and writes nothing when any validator refuses; it writes the gate summary
only after every validator passes, and never replaces an existing summary.

Where design records are stored is a caller decision and is not fixed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import yaml

from artifacts.atomic import write_json_atomic
from evaluation.metrics.study_design import (
    EXPOSED_ROLE,
    DataUseEvent,
    DateWindow,
    SelectionLog,
    ValidatedDesign,
    build_selection_log,
    validate_study_design,
)
from evaluation.metrics.study_findings import (
    EvidenceReference,
    ResearchFinding,
    validate_findings,
)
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


def _read_json_list(path: Path, name: str) -> list[Any]:
    """Read a JSON file whose root must be a list.

    Args:
        path: JSON file to read.
        name: Name of the input, used in the error message.

    Returns:
        The list stored in the file.

    Raises:
        ValueError: When the root is not a list.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, list):
        raise ValueError(f"{name} must be a JSON list: {path}")
    return document


def _data_use_events(raw: Sequence[Any]) -> list[DataUseEvent]:
    """Build data-use events from their JSON records, in order.

    Args:
        raw: Records with ``event_id``, ``purpose``, ``start`` and ``end``.

    Returns:
        Data-use events in the order given.
    """
    return [
        DataUseEvent(
            event_id=str(item["event_id"]),
            purpose=str(item["purpose"]),
            start=date.fromisoformat(str(item["start"])),
            end=date.fromisoformat(str(item["end"])),
        )
        for item in raw
    ]


def _findings(raw: Sequence[Any]) -> list[ResearchFinding]:
    """Build research findings from their JSON records, in order.

    Args:
        raw: Finding records with the fields of ``ResearchFinding``; evidence entries use the
            fields of ``EvidenceReference``.

    Returns:
        Findings in the order given.
    """
    findings: list[ResearchFinding] = []
    for item in raw:
        fields = dict(item)
        fields["evidence"] = tuple(EvidenceReference(**entry) for entry in item["evidence"])
        fields["limitations"] = tuple(str(text) for text in item.get("limitations", ()))
        findings.append(ResearchFinding(**fields))
    return findings


def _summary(gate: DesignGate) -> dict[str, Any]:
    """Return the JSON summary written after a passing gate.

    Args:
        gate: Gate result that passed every validator.

    Returns:
        A mapping with the design, protocol and selection-log identities.
    """
    return {
        "design_sha256": gate.design.design_sha256,
        "study_id": gate.design.study_id,
        "protocol_sha256": gate.protocol_sha256,
        "locked_window_excluded": gate.selection_log.locked_window_excluded,
        "data_use_events": [
            {
                "event_id": entry.event_id,
                "purpose": entry.purpose,
                "allowed": entry.allowed,
                "overlaps_exposed": entry.overlaps_exposed,
            }
            for entry in gate.selection_log.entries
        ],
        "findings": [finding.finding_id for finding in gate.findings],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Gate one design from the command line and write its summary only when it passes.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero when every validator passes, otherwise two.
    """
    parser = argparse.ArgumentParser(
        prog="python -m training.configuration.study_design_gate",
        description="Validate a frozen study design, its data uses and its findings.",
    )
    parser.add_argument("--design", required=True, type=Path, help="design record (.json/.yaml)")
    parser.add_argument(
        "--known-study",
        action="append",
        required=True,
        help="catalog study identifier the design may name; repeat for each",
    )
    parser.add_argument(
        "--data-use-log", type=Path, help="JSON list of data uses: event_id, purpose, start, end"
    )
    parser.add_argument("--findings", type=Path, help="JSON list of findings to check")
    parser.add_argument(
        "--protocol", type=Path, default=PROTOCOL_PATH, help="frozen prospective protocol"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="gate summary JSON, written only on success"
    )
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise FileExistsError(f"refusing to replace existing gate summary: {args.out}")
        events = (
            _data_use_events(_read_json_list(args.data_use_log, "data-use log"))
            if args.data_use_log
            else []
        )
        findings = _findings(_read_json_list(args.findings, "findings")) if args.findings else []
        gate = gate_study_design(
            args.design,
            known_study_ids=args.known_study,
            data_use_events=events,
            findings=findings,
            protocol_path=args.protocol,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"study design gate refused: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out, _summary(gate), default=None)
    print(json.dumps({"out": str(args.out), "design_sha256": gate.design.design_sha256}))
    return 0


__all__ = [
    "PROTOCOL_PATH",
    "DesignGate",
    "exposed_window_from_protocol",
    "gate_study_design",
    "main",
    "read_design_record",
]


if __name__ == "__main__":
    raise SystemExit(main())
