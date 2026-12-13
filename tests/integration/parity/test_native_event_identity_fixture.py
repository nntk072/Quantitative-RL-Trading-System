"""Cross-language fixture for the source-event identity of ``native/decisioning`` (NATIVE-DECISIONING item 5).

The committed ``tests/fixtures/parity/native/decisioning/event_identity_v1.json`` records the outputs of
``features.context.trade_setup_candidates.trade_setup_candidate_event_identities`` and
``trade_setup_candidate_event_time_fields`` on a fixed set of feature rows: one identified row per
executable category, plus a seeded random sweep of missing, partial, conflicting, invalid,
infinite and absent source columns. This module regenerates the file from the Python reference and
requires exact equality. The Rust crate replays the same file in
``native/decisioning/tests/event_identity.rs``.

Cell encoding: ``null`` is a missing value (None or NaN), ``"invalid"`` is a non-numeric value,
``"inf"`` and ``"-inf"`` are infinities, and any JSON number is a float. A JSON array is a
duplicate-column value; any other cell is a scalar.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_EVENT_IDENTITY=1`` to rewrite the file after an intentional
change to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from decisioning.trade_setup import (
    TRADE_SETUP_CANDIDATES,
    TRADE_SETUP_CATEGORY_COUNT,
    trade_setup_candidate_id,
)
from features.context.trade_setup_candidates import (
    trade_setup_candidate_event_identities,
    trade_setup_candidate_event_time_fields,
)

_ABSENT = object()
REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "event_identity_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_EVENT_IDENTITY"
SEED = 0x5152_4C44_0006_0001
RANDOM_ROWS = 60


def _scales() -> dict[str, int]:
    scales: dict[str, int] = {}
    for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT):
        for name, scale in trade_setup_candidate_event_time_fields(candidate_id):
            scales.setdefault(name, scale)
    return scales


def _gate_column(candidate: Any) -> str:
    side = "long" if candidate.direction == 1 else "short"
    return f"entry_idea_{candidate.idea}_{candidate.setup_timeframe}_{side}"


def _gate_columns() -> list[str]:
    return [_gate_column(candidate) for candidate in TRADE_SETUP_CANDIDATES[1:]]


def _valid_time(rng: np.random.Generator, scale: int) -> float:
    # Epoch nanoseconds, expressed in the column's own unit (ms columns hold milliseconds).
    return float(rng.integers(1_600_000_000_000_000_000, 1_900_000_000_000_000_000)) / scale


def _time_value(rng: np.random.Generator, scale: int) -> Any:
    roll = rng.random()
    if roll < 0.60:
        return _valid_time(rng, scale)
    if roll < 0.68:
        return None
    if roll < 0.72:
        return float("nan")
    if roll < 0.75:
        return float("inf")
    if roll < 0.79:
        return "not-a-number"
    if roll < 0.84:
        return [_valid_time(rng, scale), None]
    if roll < 0.90:
        return [_valid_time(rng, scale), _valid_time(rng, scale)]
    if roll < 0.95:
        value = _valid_time(rng, scale)
        return [value, value]
    return _ABSENT


def _gate_value(rng: np.random.Generator) -> Any:
    roll = rng.random()
    if roll < 0.45:
        return float(rng.uniform(0.1, 5.0))
    if roll < 0.55:
        return 0.0
    if roll < 0.65:
        return -float(rng.uniform(0.1, 5.0))
    if roll < 0.70:
        return float("nan")
    if roll < 0.75:
        return float("inf")
    if roll < 0.80:
        return "not-a-number"
    if roll < 0.85:
        return [0.0, 2.0]
    return _ABSENT


def _encode_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        assert value == "not-a-number"
        return "invalid"
    number = float(value)
    if math.isnan(number):
        return None
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _encode_row(row: dict[str, Any]) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for column, value in row.items():
        if isinstance(value, list):
            encoded[column] = [_encode_cell(item) for item in value]
        else:
            encoded[column] = _encode_cell(value)
    return encoded


def _random_row(rng: np.random.Generator, scales: dict[str, int]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for column in _gate_columns():
        value = _gate_value(rng)
        if value is not _ABSENT:
            row[column] = value
    for column, scale in scales.items():
        value = _time_value(rng, scale)
        if value is not _ABSENT:
            row[column] = value
    return row


def _identified_row(candidate_id: int, scales: dict[str, int]) -> dict[str, Any]:
    candidate = TRADE_SETUP_CANDIDATES[candidate_id]
    row: dict[str, Any] = {_gate_column(candidate): 1.0}
    rng = np.random.default_rng(SEED + candidate_id)
    for name, _ in trade_setup_candidate_event_time_fields(candidate_id):
        row[name] = _valid_time(rng, scales[name])
    return row


def _expected(row: dict[str, Any], candidate_ids: list[int] | None) -> dict[str, Any]:
    try:
        identities = trade_setup_candidate_event_identities(row, candidate_ids)
    except ValueError:
        return {"refused": True, "identities": None}
    return {
        "refused": False,
        "identities": [
            {
                "candidate_id": identity.candidate_id,
                "status": identity.status,
                "source_event_id": identity.source_event_id,
                "source_event_times_ns": [
                    [name, timestamp_ns] for name, timestamp_ns in identity.source_event_times_ns
                ],
            }
            for identity in identities
        ],
    }


def _document() -> dict[str, Any]:
    scales = _scales()
    event_fields: list[dict[str, object]] = []
    for candidate_id in range(0, TRADE_SETUP_CATEGORY_COUNT):
        if candidate_id == 0:
            event_fields.append({"candidate_id": 0, "fields": None})
            continue
        event_fields.append(
            {
                "candidate_id": candidate_id,
                "fields": [
                    [name, scale]
                    for name, scale in trade_setup_candidate_event_time_fields(candidate_id)
                ],
            }
        )

    cases: list[dict[str, Any]] = []
    for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT):
        row = _identified_row(candidate_id, scales)
        cases.append({"row": _encode_row(row), "candidate_ids": None, **_expected(row, None)})

    rng = np.random.default_rng(SEED)
    for _ in range(RANDOM_ROWS):
        row = _random_row(rng, scales)
        if rng.random() < 0.6:
            candidate_ids = None
        else:
            candidate_ids = [
                int(item) for item in rng.integers(0, TRADE_SETUP_CATEGORY_COUNT, size=4)
            ]
            candidate_ids.append(candidate_ids[0])
        cases.append(
            {
                "row": _encode_row(row),
                "candidate_ids": candidate_ids,
                **_expected(row, candidate_ids),
            }
        )

    # Refusals: the out-of-range identifier and the empty row with an explicit NO_TRADE request.
    cases.append(
        {
            "row": {},
            "candidate_ids": [TRADE_SETUP_CATEGORY_COUNT],
            **_expected({}, [TRADE_SETUP_CATEGORY_COUNT]),
        }
    )
    cases.append({"row": {}, "candidate_ids": [0], **_expected({}, [0])})

    return {
        "schema_version": "native_event_identity.v1",
        "semantics_version": "native-decisioning.event-identity.v1",
        "generator": "tests/integration/parity/test_native_event_identity_fixture.py",
        "seed": SEED,
        "event_time_fields": event_fields,
        "identities": cases,
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_python_reference_refuses_no_trade_fields_and_out_of_range_identifiers() -> None:
    with pytest.raises(ValueError):
        trade_setup_candidate_event_time_fields(0)
    with pytest.raises(ValueError):
        trade_setup_candidate_event_time_fields(TRADE_SETUP_CATEGORY_COUNT)
    with pytest.raises(ValueError):
        trade_setup_candidate_event_identities({}, [TRADE_SETUP_CATEGORY_COUNT])


def test_python_reference_keeps_source_times_beyond_i64_that_native_refuses() -> None:
    # Recorded divergence: the native step refuses a source time outside the i64 nanosecond range.
    # The reference keeps the arbitrary-precision integer and identifies the event.
    row = {
        "entry_idea_standard_deviation_M1_long": 1.0,
        "standard_deviation_leg_start_time_ns": 1e30,
        "standard_deviation_leg_end_time_ns": 1e30,
    }
    candidate_id = trade_setup_candidate_id("standard_deviation", "M1", 1)
    identities = trade_setup_candidate_event_identities(row, [candidate_id])
    assert len(identities) == 1
    assert identities[0].status == "identified"
    assert identities[0].source_event_times_ns[0][1] == int(round(1e30)) > 2**63
