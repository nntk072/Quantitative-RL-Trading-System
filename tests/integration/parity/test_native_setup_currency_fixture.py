"""Cross-language fixture for the setup currency check of ``native/decisioning``.

This covers ``features.context.trade_setup_candidates.trade_setup_event_is_current``
(NATIVE-DECISIONING item 5). The committed ``tests/fixtures/parity/native/decisioning/setup_currency_v1.json``
records, for each case, a source identity, a later feature row and the reference's
``(current, reason)`` pair. Each executable category contributes its identified base row and
seeded mutations of it (dropped columns, missing, invalid, infinite, duplicate, conflicting and
partial source times, inactive or invalid state, and wrong-sign direction). Identity-level cases
cover an absent, unresolved, empty, NO_TRADE or out-of-catalog identity, a missing or extra time,
and a repeated time name. This module regenerates the file from the Python reference and requires
exact equality. The Rust crate replays the same file in ``native/decisioning/tests/setup_currency.rs``.

Cell encoding is that of ``test_native_event_identity_fixture``: ``null`` is missing, ``"invalid"``
is non-numeric, ``"inf"`` and ``"-inf"`` are infinities, a JSON number is a float, and a JSON array
is a duplicate-column value.

Recorded divergence: a source time outside ``i64`` is refused natively; the reference reports
``source_setup_replaced`` for it. ``test_python_reference_reports_replaced_for_a_time_beyond_i64``
pins that behaviour. No such row is written into the fixture.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_SETUP_CURRENCY=1`` to rewrite the file after an intentional
change to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import (
    TRADE_SETUP_CANDIDATES,
    TRADE_SETUP_CATEGORY_COUNT,
    trade_setup_candidate_id,
)
from features.context.trade_setup_candidates import (
    TradeSetupEventIdentity,
    trade_setup_candidate_event_identities,
    trade_setup_candidate_event_time_fields,
    trade_setup_event_is_current,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "setup_currency_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_SETUP_CURRENCY"
SEED = 0x5152_4C44_0008_0001
MUTATED_ROWS_PER_CATEGORY = 5
IDENTITY_CATEGORY_SAMPLE = (1, 2, 7, 20, 50, 108)
_NOT_A_NUMBER = "not-a-number"
_TIME_BASE_NS = 1_600_000_000_000_000_000
_MUTATIONS = (
    "drop",
    "time_shift",
    "time_missing",
    "time_invalid",
    "time_inf",
    "time_duplicate",
    "time_conflict",
    "time_partial",
    "pulse_missing",
    "state_zero",
    "state_negative",
    "state_nan",
    "state_invalid",
    "state_partial",
    "direction_flip",
    "direction_zero",
    "direction_nan",
    "direction_mixed",
)


def _side(direction: int) -> str:
    return "long" if direction == 1 else "short"


def _gate_column(candidate: Any) -> str:
    return f"entry_idea_{candidate.idea}_{candidate.setup_timeframe}_{_side(candidate.direction)}"


def _valid_time(rng: np.random.Generator, scale: int) -> float:
    # Epoch nanoseconds, expressed in the column's own unit (millisecond columns hold milliseconds).
    return float(rng.integers(_TIME_BASE_NS, _TIME_BASE_NS + 300_000_000_000_000_000)) / scale


def _state_columns(candidate: Any) -> dict[str, float]:
    """The state columns that the reference reads for an executable category, all active."""
    prefix = "" if candidate.setup_timeframe == "M1" else f"{candidate.setup_timeframe}_"
    side = "bull" if candidate.direction == 1 else "bear"
    direction = float(candidate.direction)
    if candidate.idea == "po3":
        return {
            f"{prefix}po3_distribution_after_ifvg": 1.0,
            f"{prefix}ifvg_{side}_active": 1.0,
            f"{prefix}po3_distribution_direction": direction,
        }
    if candidate.idea == "order_block":
        return {f"{prefix}ob_{side}_active": 1.0}
    if candidate.idea == "fvg_retest":
        return {f"{prefix}fvg_{side}_active": 1.0}
    if candidate.idea in {"ifvg_retest", "ifvg_unretested"}:
        return {f"{prefix}ifvg_{side}_active": 1.0}
    if candidate.idea == "standard_deviation":
        return {
            f"{prefix}standard_deviation_leg_valid": 1.0,
            f"{prefix}standard_deviation_leg_direction": direction,
        }
    raise ValueError(candidate.idea)


def _pulse_column(candidate: Any) -> str | None:
    prefix = "" if candidate.setup_timeframe == "M1" else f"{candidate.setup_timeframe}_"
    side = "bull" if candidate.direction == 1 else "bear"
    if candidate.idea == "order_block":
        return f"{prefix}ob_{side}_retest_confirmed_at_time_ns"
    if candidate.idea == "fvg_retest":
        return f"{prefix}fvg_{side}_retest_confirmed_at_time_ns"
    if candidate.idea == "ifvg_retest":
        return f"{prefix}ifvg_{side}_retest_confirmed_at_time_ns"
    return None


def _base_row(candidate_id: int, rng: np.random.Generator) -> dict[str, Any]:
    candidate = TRADE_SETUP_CANDIDATES[candidate_id]
    row: dict[str, Any] = {_gate_column(candidate): 1.0}
    for name, scale in trade_setup_candidate_event_time_fields(candidate_id):
        row[name] = _valid_time(rng, scale)
    row.update(_state_columns(candidate))
    return row


def _time_names(candidate_id: int) -> list[tuple[str, int]]:
    return list(trade_setup_candidate_event_time_fields(candidate_id))


def _mutated_value(rng: np.random.Generator, kind: str, scale: int, current: Any) -> Any:
    if kind == "time_shift":
        return _valid_time(rng, scale)
    if kind == "time_missing":
        return None
    if kind == "time_invalid":
        return _NOT_A_NUMBER
    if kind == "time_inf":
        return float("inf")
    if kind == "time_duplicate":
        return [current, current]
    if kind == "time_conflict":
        return [current, _valid_time(rng, scale)]
    if kind == "time_partial":
        return [current, None]
    raise ValueError(kind)


def _mutate(rng: np.random.Generator, candidate_id: int, base: dict[str, Any]) -> dict[str, Any]:
    candidate = TRADE_SETUP_CANDIDATES[candidate_id]
    row = dict(base)
    time_fields = _time_names(candidate_id)
    state = list(_state_columns(candidate))
    for _ in range(int(rng.integers(1, 4))):
        operation = _MUTATIONS[int(rng.integers(len(_MUTATIONS)))]
        if operation == "drop":
            names = list(row)
            del row[names[int(rng.integers(len(names)))]]
        elif operation.startswith("time_"):
            name, scale = time_fields[int(rng.integers(len(time_fields)))]
            row[name] = _mutated_value(rng, operation, scale, base[name])
        elif operation == "pulse_missing":
            pulse = _pulse_column(candidate)
            if pulse is not None and pulse in row:
                row[pulse] = None
        elif operation.startswith("state_"):
            name = state[int(rng.integers(len(state)))]
            if name.endswith("_direction"):
                continue
            row[name] = {
                "state_zero": 0.0,
                "state_negative": -1.0,
                "state_nan": float("nan"),
                "state_invalid": _NOT_A_NUMBER,
                "state_partial": [1.0, 0.0],
            }[operation]
        elif operation.startswith("direction_"):
            directions = [name for name in state if name.endswith("_direction")]
            if not directions:
                continue
            name = directions[0]
            direction = float(candidate.direction)
            row[name] = {
                "direction_flip": -direction,
                "direction_zero": 0.0,
                "direction_nan": float("nan"),
                "direction_mixed": [direction, -direction],
            }[operation]
    return row


def _encode_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        assert value == _NOT_A_NUMBER
        return "invalid"
    number = float(value)
    if math.isnan(number):
        return None
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _encode_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        column: [_encode_cell(item) for item in value]
        if isinstance(value, list)
        else _encode_cell(value)
        for column, value in row.items()
    }


def _series(row: dict[str, Any]) -> pd.Series:
    names: list[str] = []
    values: list[Any] = []
    for name, value in row.items():
        for item in value if isinstance(value, list) else [value]:
            names.append(name)
            values.append(item)
    return pd.Series(values, index=names, dtype=object)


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


def _case(identity: TradeSetupEventIdentity | None, row: dict[str, Any]) -> dict[str, Any]:
    current, reason = trade_setup_event_is_current(identity, _series(row))
    return {
        "identity": _encode_identity(identity),
        "row": _encode_row(row),
        "current": current,
        "reason": reason,
    }


def _identified(candidate_id: int, base: dict[str, Any]) -> TradeSetupEventIdentity:
    identities = trade_setup_candidate_event_identities(base, [candidate_id])
    assert len(identities) == 1 and identities[0].status == "identified"
    return identities[0]


def _identity_variants(
    candidate_id: int, identity: TradeSetupEventIdentity, base: dict[str, Any]
) -> list[dict[str, Any]]:
    times = list(identity.source_event_times_ns)
    first_name, first_value = times[0]
    wrong = first_value + 1
    event_id = identity.source_event_id
    variants: list[TradeSetupEventIdentity | None] = [
        None,
        TradeSetupEventIdentity(
            candidate_id, None, identity.source_event_times_ns, "missing_source_event_time"
        ),
        TradeSetupEventIdentity(
            candidate_id, None, identity.source_event_times_ns, "conflicting_source_event_times"
        ),
        TradeSetupEventIdentity(candidate_id, None, identity.source_event_times_ns, "identified"),
        TradeSetupEventIdentity(candidate_id, "", identity.source_event_times_ns, "identified"),
        TradeSetupEventIdentity(0, event_id, identity.source_event_times_ns, "identified"),
        TradeSetupEventIdentity(
            TRADE_SETUP_CATEGORY_COUNT, event_id, identity.source_event_times_ns, "identified"
        ),
        TradeSetupEventIdentity(candidate_id, event_id, tuple(times[:-1]), "identified"),
        TradeSetupEventIdentity(
            candidate_id, event_id, tuple([*times, ("bogus_field", 1)]), "identified"
        ),
        # A repeated name keeps its last value: a correct last value is current, a wrong one replaced.
        TradeSetupEventIdentity(
            candidate_id,
            event_id,
            tuple([(first_name, wrong), *times[1:], (first_name, first_value)]),
            "identified",
        ),
        TradeSetupEventIdentity(
            candidate_id,
            event_id,
            tuple([(first_name, first_value), *times[1:], (first_name, wrong)]),
            "identified",
        ),
        TradeSetupEventIdentity(candidate_id, event_id, tuple(reversed(times)), "identified"),
    ]
    return [_case(variant, base) for variant in variants]


def _document() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT):
        rng = np.random.default_rng(SEED + candidate_id)
        base = _base_row(candidate_id, rng)
        identity = _identified(candidate_id, base)
        cases.append(_case(identity, base))
        for _ in range(MUTATED_ROWS_PER_CATEGORY):
            cases.append(_case(identity, _mutate(rng, candidate_id, base)))
        if candidate_id in IDENTITY_CATEGORY_SAMPLE:
            cases.extend(_identity_variants(candidate_id, identity, base))
    cases.append(_case(None, {}))
    return {
        "schema_version": "native_setup_currency.v1",
        "semantics_version": "native-decisioning.setup-currency.v1",
        "generator": "tests/integration/parity/test_native_setup_currency_fixture.py",
        "seed": SEED,
        "cases": cases,
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_every_reason_and_both_outcomes() -> None:
    cases = _document()["cases"]
    reasons = {case["reason"] for case in cases}
    assert {
        "",
        "source_setup_identity_unavailable",
        "source_setup_state_unavailable",
        "source_setup_invalidated",
        "source_setup_replaced",
    } <= reasons
    assert sum(1 for case in cases if case["current"]) >= TRADE_SETUP_CATEGORY_COUNT - 1


def test_python_reference_reports_replaced_for_a_time_beyond_i64() -> None:
    # Recorded divergence: the native step refuses a source time outside the i64 nanosecond range.
    # The reference keeps the arbitrary-precision integer and reports the setup as replaced.
    candidate_id = trade_setup_candidate_id("standard_deviation", "M1", 1)
    base = _base_row(candidate_id, np.random.default_rng(SEED))
    identity = _identified(candidate_id, base)
    first_field, _scale = _time_names(candidate_id)[0]
    base[first_field] = 1e30
    assert trade_setup_event_is_current(identity, _series(base)) == (
        False,
        "source_setup_replaced",
    )


def test_pulse_confirmation_may_disappear_while_the_zone_stays_active() -> None:
    candidate_id = trade_setup_candidate_id("order_block", "M5", -1)
    base = _base_row(candidate_id, np.random.default_rng(SEED))
    identity = _identified(candidate_id, base)
    pulse = _pulse_column(TRADE_SETUP_CANDIDATES[candidate_id])
    assert pulse is not None
    base[pulse] = None
    assert trade_setup_event_is_current(identity, _series(base)) == (True, "")
