"""Cross-language fixture for the setup-identity ledger record of ``native/decisioning``.

This covers ``features.context.trade_setup_candidates.trade_setup_event_identity_record``
(NATIVE-DECISIONING item 5). The committed ``tests/fixtures/parity/native/decisioning/identity_record_v1.json``
records, for each case, a resolved identity and the ledger dict that the reference serializes from
it. Every executable category contributes one identity per status (identified, missing and
conflicting), with seeded source-time values, plus variants: an empty-string identifier, an
identity with no source times, and the i64 boundary values. The absent identity serializes to an
empty mapping. The Rust crate replays the same file in ``native/decisioning/tests/identity_record.rs``.

The reference is a pure mapping of identity fields, so the identities are constructed directly
rather than derived from feature rows. This module regenerates the file from the Python reference
and requires exact equality.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_IDENTITY_RECORD=1`` to rewrite the file after an intentional
change to the Python reference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from features.context.trade_setup_candidates import (
    TRADE_SETUP_EVENT_IDENTITY_VERSION,
    TradeSetupEventIdentity,
    TradeSetupEventIdentityStatus,
    trade_setup_candidate_event_time_fields,
    trade_setup_event_identity_record,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "identity_record_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_IDENTITY_RECORD"
SEED = 0x5152_4C44_0009_0001
CATEGORY_COUNT = 109
STATUSES: tuple[TradeSetupEventIdentityStatus, ...] = (
    "identified",
    "missing_source_event_time",
    "conflicting_source_event_times",
)
_TIME_BASE_NS = 1_600_000_000_000_000_000
_I64_MAX = 2**63 - 1
_I64_MIN = -(2**63)


def _times(candidate_id: int, rng: np.random.Generator) -> tuple[tuple[str, int], ...]:
    return tuple(
        (name, int(rng.integers(_TIME_BASE_NS, _TIME_BASE_NS + 300_000_000_000_000_000)))
        for name, _scale in trade_setup_candidate_event_time_fields(candidate_id)
    )


def _encode_identity(identity: TradeSetupEventIdentity | None) -> dict[str, Any] | None:
    if identity is None:
        return None
    return {
        "candidate_id": identity.candidate_id,
        "source_event_id": identity.source_event_id,
        "status": identity.status,
        "source_event_times_ns": [
            [name, timestamp_ns] for name, timestamp_ns in identity.source_event_times_ns
        ],
    }


def _case(identity: TradeSetupEventIdentity | None) -> dict[str, Any]:
    return {
        "identity": _encode_identity(identity),
        "record": trade_setup_event_identity_record(identity),
    }


def _document() -> dict[str, Any]:
    cases: list[dict[str, Any]] = [_case(None)]
    for candidate_id in range(1, CATEGORY_COUNT):
        rng = np.random.default_rng(SEED + candidate_id)
        status = STATUSES[candidate_id % len(STATUSES)]
        times = _times(candidate_id, rng)
        event_id = (
            None
            if status != "identified"
            else f"src-{candidate_id}-{int(rng.integers(1 << 32)):08x}"
        )
        cases.append(_case(TradeSetupEventIdentity(candidate_id, event_id, times, status)))
    # Variants on the first executable category: identifier forms, time forms and i64 bounds.
    rng = np.random.default_rng(SEED)
    times = _times(1, rng)
    names = [name for name, _ in times]
    variants = [
        TradeSetupEventIdentity(1, "", times, "identified"),
        TradeSetupEventIdentity(1, None, times, "identified"),
        TradeSetupEventIdentity(1, "src", (), "identified"),
        TradeSetupEventIdentity(1, "src", ((names[0], _I64_MAX),), "identified"),
        TradeSetupEventIdentity(
            1, "src", ((names[0], _I64_MIN),), "conflicting_source_event_times"
        ),
        TradeSetupEventIdentity(
            1, "src", ((names[0], -1), (names[0], 0)), "missing_source_event_time"
        ),
        TradeSetupEventIdentity(CATEGORY_COUNT - 1, "src-max", times, "identified"),
    ]
    cases.extend(_case(variant) for variant in variants)
    return {
        "schema_version": "native_identity_record.v1",
        "semantics_version": "native-decisioning.identity-record.v1",
        "generator": "tests/integration/parity/test_native_identity_record_fixture.py",
        "seed": SEED,
        "version": TRADE_SETUP_EVENT_IDENTITY_VERSION,
        "cases": cases,
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_every_status_and_the_absent_identity() -> None:
    cases = _document()["cases"]
    statuses = {case["identity"]["status"] for case in cases if case["identity"] is not None}
    assert statuses == set(STATUSES)
    assert any(case["identity"] is None and case["record"] == {} for case in cases)
    assert sum(1 for case in cases if case["identity"] is not None) >= CATEGORY_COUNT - 1


def test_record_is_a_pure_mapping_of_the_identity_fields() -> None:
    identity = TradeSetupEventIdentity(1, None, (("a_time", 5),), "missing_source_event_time")
    assert trade_setup_event_identity_record(identity) == {
        "trade_setup_event_identity_version": TRADE_SETUP_EVENT_IDENTITY_VERSION,
        "trade_setup_source_event_id": None,
        "trade_setup_source_event_identity_status": "missing_source_event_time",
        "trade_setup_source_event_times_ns": [{"field": "a_time", "time_ns": 5}],
    }
