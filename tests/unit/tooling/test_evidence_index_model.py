"""Label, status and reference rules of the evidence index model."""

from __future__ import annotations

import math

import pytest
from tools.documentation.evidence_index.model import (
    CLAIM_SUPPORTED,
    LABEL_BENCHMARK,
    LABEL_FULL_RUN,
    LABEL_INCOMPLETE,
    LABEL_INVALID,
    LABEL_PILOT,
    QUESTION_PLACEHOLDER,
    QUESTION_REPORTED,
    QUESTION_SUPPORTED,
    Claim,
    EvidenceIndex,
    OutputRecord,
    Question,
    Reference,
    dangling_references,
    derive_label,
    dump_json,
)


@pytest.mark.parametrize(
    ("purpose", "engineering", "outcome", "expected"),
    [
        (LABEL_BENCHMARK, "succeeded", "complete", LABEL_BENCHMARK),
        (LABEL_PILOT, "succeeded", "negative", LABEL_PILOT),
        (LABEL_FULL_RUN, "succeeded", "breached", LABEL_FULL_RUN),
        (LABEL_PILOT, "succeeded", "invalid", LABEL_INVALID),
        (LABEL_FULL_RUN, "failed", "complete", LABEL_INCOMPLETE),
        (LABEL_PILOT, "succeeded", "not_evaluated", LABEL_INCOMPLETE),
        (LABEL_PILOT, "succeeded", "incomplete", LABEL_INCOMPLETE),
        (LABEL_PILOT, "interrupted", "invalid", LABEL_INVALID),
    ],
)
def test_run_label_is_derived_from_status_and_outcome(
    purpose: str, engineering: str, outcome: str, expected: str
) -> None:
    assert (
        derive_label(purpose=purpose, engineering_status=engineering, scientific_outcome=outcome)
        == expected
    )


def test_dangling_references_names_each_undeclared_target() -> None:
    declared = {"source": {"s1"}, "question": {"q1"}}
    references = [
        Reference("question", "q1", "source", "s1"),
        Reference("question", "q1", "source", "s2"),
        Reference("output", "T1", "question", "q9"),
    ]

    violations = dangling_references(references, declared)

    assert violations == [
        "dangling reference: question q1 names undeclared source 's2'",
        "dangling reference: output T1 names undeclared question 'q9'",
    ]


def test_canonical_json_is_stable_and_refuses_non_finite_numbers() -> None:
    assert dump_json({"b": 1, "a": [2.5]}) == b'{\n  "a": [\n    2.5\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError):
        dump_json({"x": math.nan})


def test_question_status_distinguishes_claim_rows_and_placeholders() -> None:
    questions = (
        Question("Q1", "supported", ()),
        Question("Q2", "reported only", ()),
        Question("Q3", "nothing recorded", ()),
    )
    output = OutputRecord(
        output_id="T1",
        kind="table",
        title="t",
        view_id="V1",
        source_sha256="0" * 64,
        regeneration_command="cmd",
        reported_rows=1,
        missing_value_rows=0,
        withheld_rows=0,
        placeholder_rows=0,
        question_ids=("Q2",),
        method_id="M1",
        files=(),
    )
    claim = Claim("C1", "Q1", CLAIM_SUPPORTED, "text", ("F1",), "validated")
    index = EvidenceIndex(
        manifest_sha256="0" * 64,
        protocol=None,
        sources=(),
        questions=questions,
        methods=(),
        runs=(),
        findings=(),
        claims=(claim,),
        outputs=(output,),
        references=(),
    )

    assert index.question_status() == {
        "Q1": QUESTION_SUPPORTED,
        "Q2": QUESTION_REPORTED,
        "Q3": QUESTION_PLACEHOLDER,
    }
