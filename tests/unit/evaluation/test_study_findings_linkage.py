"""Tests that research findings cite a frozen design and reconciled evidence."""

from __future__ import annotations

from dataclasses import replace

import pytest

from evaluation.metrics.study_findings import (
    ECONOMIC,
    ENGINEERING_THROUGHPUT,
    EvidenceReference,
    FindingValidationError,
    ResearchFinding,
    partition_findings,
    validate_findings,
)
from tests.unit.evaluation.research_statistics_support import valid_design

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _evidence(digest: str = DIGEST_A, reconciled: bool = True) -> EvidenceReference:
    """Build an evidence reference for a synthetic artifact digest.

    Args:
        digest: SHA-256 hexadecimal digest of the artifact.
        reconciled: Whether the artifact was reconciled.

    Returns:
        Evidence reference with a reconciliation id when reconciled.
    """
    return EvidenceReference(
        artifact_kind="trade_ledger",
        sha256=digest,
        reconciled=reconciled,
        reconciliation_id="recon-001" if reconciled else None,
    )


def _economic(**overrides: object) -> ResearchFinding:
    """Build a complete, positive-eligible economic finding and apply overrides.

    Args:
        **overrides: Field values replacing the defaults.

    Returns:
        Economic finding under the synthetic design.
    """
    design = valid_design()
    base = ResearchFinding(
        finding_id="F-primary",
        evidence_class=ECONOMIC,
        design_sha256=design.design_sha256,
        metric="net_return_initial_equity_pct",
        status="positive",
        estimate=1.2,
        lower=0.4,
        upper=2.0,
        p_value=0.01,
        adjusted_p_value=0.03,
        expected_units=6,
        observed_units=6,
        hard_gate_passed=True,
        evidence=(_evidence(),),
        limitations=("six synthetic seeds; no exposed-period data used",),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def _throughput(**overrides: object) -> ResearchFinding:
    """Build an engineering-throughput finding and apply overrides.

    Args:
        **overrides: Field values replacing the defaults.

    Returns:
        Throughput finding with no economic test fields.
    """
    design = valid_design()
    base = ResearchFinding(
        finding_id="T-steps",
        evidence_class=ENGINEERING_THROUGHPUT,
        design_sha256=design.design_sha256,
        metric="env_steps_per_second",
        status="measured",
        estimate=12_000.0,
        lower=11_000.0,
        upper=13_000.0,
        p_value=None,
        adjusted_p_value=None,
        expected_units=None,
        observed_units=None,
        hard_gate_passed=None,
        evidence=(_evidence(DIGEST_B),),
        limitations=("synthetic timing fixture; not an economic result",),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def test_complete_positive_finding_links_to_the_design_and_passes() -> None:
    findings = validate_findings([_economic()], valid_design())
    assert findings[0].finding_id == "F-primary"


def test_positive_claim_requires_rule_satisfying_p_value_and_lower_bound() -> None:
    design = valid_design()
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings(
            [
                _economic(finding_id="p-high", adjusted_p_value=0.2),
                _economic(finding_id="lower-zero", lower=0.0),
                _economic(finding_id="no-gate", hard_gate_passed=False),
                _economic(finding_id="no-p", p_value=None, adjusted_p_value=None),
            ],
            design,
        )
    violations = excinfo.value.violations
    assert any("p-high" in item and "alpha" in item for item in violations)
    assert any("lower-zero" in item and "lower bound above zero" in item for item in violations)
    assert any("no-gate" in item and "gate" in item for item in violations)
    assert any("no-p" in item and "alpha" in item for item in violations)


def test_raw_p_value_is_used_when_no_multiplicity_adjustment_is_declared() -> None:
    finding = _economic(finding_id="raw", adjusted_p_value=None, p_value=0.2)
    with pytest.raises(FindingValidationError, match="alpha"):
        validate_findings([finding], valid_design())


def test_partial_denominator_cannot_be_reported_as_positive_or_negative() -> None:
    design = valid_design()
    partial = _economic(finding_id="partial-pos", observed_units=5)
    with pytest.raises(FindingValidationError, match="partial denominator"):
        validate_findings([partial], design)
    negative = _economic(
        finding_id="partial-neg",
        status="negative",
        observed_units=5,
        estimate=0.1,
        lower=-1.0,
        upper=0.5,
    )
    with pytest.raises(FindingValidationError, match="partial denominator"):
        validate_findings([negative], design)


def test_incomplete_and_no_trade_outcomes_are_retained_as_findings() -> None:
    design = valid_design()
    incomplete = _economic(
        finding_id="incomplete",
        status="incomplete",
        observed_units=4,
        estimate=None,
        lower=None,
        upper=None,
        p_value=None,
        adjusted_p_value=None,
        hard_gate_passed=False,
    )
    no_trade = _economic(
        finding_id="no-trade",
        status="no_trade",
        estimate=0.0,
        lower=0.0,
        upper=0.0,
        p_value=None,
        adjusted_p_value=None,
        hard_gate_passed=True,
    )
    rows = validate_findings([incomplete, no_trade], design)
    assert [row.status for row in rows] == ["incomplete", "no_trade"]


def test_design_digest_must_match_the_frozen_design() -> None:
    with pytest.raises(FindingValidationError, match="does not cite the frozen design"):
        validate_findings([_economic(design_sha256=DIGEST_C)], valid_design())


def test_undeclared_metric_and_unknown_status_are_refused() -> None:
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings(
            [
                _economic(finding_id="m", metric="sharpe_undeclared"),
                _economic(finding_id="s", status="profitable"),
            ],
            valid_design(),
        )
    assert any("not declared in the design" in item for item in excinfo.value.violations)
    assert any("not an economic status" in item for item in excinfo.value.violations)


def test_unreconciled_or_missing_evidence_and_missing_limitations_are_refused() -> None:
    design = valid_design()
    unreconciled = _economic(
        finding_id="unrec",
        status="negative",
        estimate=0.1,
        lower=-1.0,
        upper=0.5,
        evidence=(replace(_evidence(), reconciled=False, reconciliation_id=None),),
    )
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings([unreconciled], design)
    assert any("is not reconciled" in item for item in excinfo.value.violations)

    no_evidence = _economic(finding_id="none", evidence=())
    no_limits = _economic(finding_id="limits", limitations=())
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings([no_evidence, no_limits], design)
    assert any("no evidence is linked" in item for item in excinfo.value.violations)
    assert any("limitations must be stated" in item for item in excinfo.value.violations)


def test_reconciled_evidence_needs_a_reconciliation_id_and_sha256_digest() -> None:
    design = valid_design()
    no_id = _economic(
        finding_id="noid",
        status="negative",
        estimate=0.1,
        lower=-1.0,
        upper=0.5,
        evidence=(replace(_evidence(), reconciliation_id=None),),
    )
    bad_digest = _economic(
        finding_id="digest",
        status="negative",
        estimate=0.1,
        lower=-1.0,
        upper=0.5,
        evidence=(replace(_evidence(), sha256="not-a-digest"),),
    )
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings([no_id, bad_digest], design)
    assert any("lacks a reconciliation id" in item for item in excinfo.value.violations)
    assert any("evidence digest is not SHA-256" in item for item in excinfo.value.violations)


def test_interval_ordering_and_p_value_range_are_checked() -> None:
    design = valid_design()
    inverted = _economic(finding_id="inverted", lower=3.0, upper=1.0)
    outside = _economic(finding_id="outside", estimate=5.0, lower=0.4, upper=2.0)
    bad_p = _economic(finding_id="badp", p_value=1.5, adjusted_p_value=None)
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings([inverted, outside, bad_p], design)
    violations = excinfo.value.violations
    assert any("lower bound exceeds upper bound" in item for item in violations)
    assert any("outside its interval" in item for item in violations)
    assert any("must lie in [0, 1]" in item for item in violations)


def test_observed_units_cannot_exceed_the_declared_denominator() -> None:
    with pytest.raises(FindingValidationError, match="outside the expected denominator"):
        validate_findings([_economic(observed_units=7)], valid_design())


def test_throughput_rows_stay_separate_from_economic_claims() -> None:
    design = valid_design()
    rows = validate_findings([_economic(), _throughput()], design)
    groups = partition_findings(rows)
    assert [row.finding_id for row in groups[ECONOMIC]] == ["F-primary"]
    assert [row.finding_id for row in groups[ENGINEERING_THROUGHPUT]] == ["T-steps"]


def test_throughput_cannot_carry_economic_fields_or_economic_metrics() -> None:
    design = valid_design()
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings(
            [
                _throughput(finding_id="with-p", p_value=0.01),
                _throughput(finding_id="as-return", metric="net_return_initial_equity_pct"),
                _throughput(finding_id="bad-status", status="positive"),
            ],
            design,
        )
    violations = excinfo.value.violations
    assert any("cannot carry economic test fields" in item for item in violations)
    assert any("economic metric cannot be reported as throughput" in item for item in violations)
    assert any("not a throughput status" in item for item in violations)


def test_economic_status_cannot_be_used_for_throughput_or_vice_versa() -> None:
    with pytest.raises(FindingValidationError, match="not a throughput metric"):
        validate_findings([_throughput(metric="sharpe_like")], valid_design())


def test_same_evidence_cannot_back_both_economic_and_throughput_findings() -> None:
    shared = _evidence(DIGEST_A)
    with pytest.raises(FindingValidationError, match="both economic and throughput"):
        validate_findings(
            [
                _economic(evidence=(shared,)),
                _throughput(evidence=(shared,)),
            ],
            valid_design(),
        )


def test_duplicate_and_unknown_finding_identifiers_are_refused() -> None:
    with pytest.raises(FindingValidationError) as excinfo:
        validate_findings(
            [_economic(), _economic(), _economic(evidence_class="benchmark")],
            valid_design(),
        )
    assert any("duplicate finding_id" in item for item in excinfo.value.violations)
    assert any("unknown evidence class" in item for item in excinfo.value.violations)
