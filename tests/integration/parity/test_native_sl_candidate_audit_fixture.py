"""Cross-language fixture for the stop audit ``sl_candidate_audit`` of ``native/decisioning``.

This covers the audit that ``trading.orders.stops.stop_menu`` returns beside the stop menu, and
that ``place_strategy_order`` attaches to its geometry (NATIVE-DECISIONING item 5). The audit is
diagnostic: it does not feed the selected geometry, but it is pure over the recorded row and the
strategy snapshot, so it is ported.

The committed ``tests/fixtures/parity/native/decisioning/sl_candidate_audit_v1.json`` lists, for each case of
``protective_menus_v1.json`` (same index, same inputs, same order), the audit rows the reference
returns, or ``refused`` when the reference raises ``ValueError``. The inputs are not repeated here:
the case inputs come from ``test_native_protective_menus_fixture`` and the Rust test replays both
files together.

Encoding: a float is a JSON number, except that ``NaN`` is ``"nan"`` and infinities are ``"inf"``
and ``"-inf"``. An absent key is absent from the JSON object, and ``None`` is ``null``. The keys
``selected`` and ``provenance`` are present only where the reference sets them.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_SL_CANDIDATE_AUDIT=1`` to rewrite the file after an
intentional change to the Python reference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tests.integration.parity.test_native_protective_menus_fixture import (
    _encode_float,
    _geometry,
    _handcrafted,
    _random_cases,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "sl_candidate_audit_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_SL_CANDIDATE_AUDIT"


def _encode_value(value: Any) -> Any:
    """A JSON value for one audit field: dict, list, string, bool, number or None."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return _encode_float(value)
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _encode_value(item) for key, item in value.items()}
    raise TypeError(f"unexpected audit value {value!r}")


def _cases() -> list[dict[str, Any]]:
    """The protective-menu cases in fixture order."""
    return [*_handcrafted(), *_random_cases()]


def _result(case: dict[str, Any]) -> dict[str, Any]:
    """The reference's audit rows for one case, or a refusal marker."""
    try:
        geometry = _geometry(case)
    except ValueError:
        return {"refused": True, "audit": None}
    return {
        "refused": False,
        "audit": [_encode_value(dict(item)) for item in geometry.sl_candidate_audit],
    }


def _document() -> dict[str, Any]:
    return {
        "schema_version": "native_sl_candidate_audit.v1",
        "semantics_version": "native-decisioning.sl-candidate-audit.v1",
        "generator": "tests/integration/parity/test_native_sl_candidate_audit_fixture.py",
        "source_fixture": "tests/fixtures/parity/native/decisioning/protective_menus_v1.json",
        "cases": [{"index": index, **_result(case)} for index, case in enumerate(_cases())],
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_every_audit_reason_and_provenance() -> None:
    rows = [
        row for case in _document()["cases"] if case["audit"] is not None for row in case["audit"]
    ]
    reasons = {row["reason"] for row in rows}
    assert {"wrong_side", "below_min_distance", "manipulation_filter"} <= reasons
    assert {
        "missing_decision_time",
        "missing_provenance",
        "invalid_age",
        "unconfirmed_or_future_reference",
    } & reasons
    assert "standard_deviation_stop_level_must_be_1" in reasons
    assert "below_entry_timeframe_floor" in reasons
    assert any(row["status"] == "eligible" and row["selected"] for row in rows)
    assert any(row.get("provenance") for row in rows)
    assert any(row.get("schema") is None and "timeframes" in row for row in rows)
    assert sum(1 for case in _document()["cases"] if case["refused"]) >= 8


def test_python_reference_sets_selected_only_when_a_stop_is_chosen() -> None:
    for case in _document()["cases"]:
        if case["audit"] is None or not case["audit"]:
            continue
        selected = [row["selected"] for row in case["audit"] if "selected" in row]
        assert len(selected) in (0, len(case["audit"]))


def test_audit_key_presence_follows_the_reference() -> None:
    # Every early schema rejection carries the four schema keys, whatever their values.
    rows = [
        row
        for case in _document()["cases"]
        if case["audit"] is not None
        for row in case["audit"]
        if row["reason"]
        in {
            "missing_decision_time",
            "missing_provenance",
            "invalid_age",
            "unconfirmed_or_future_reference",
        }
    ]
    for row in rows:
        assert {"timeframe", "pivot_time_ms", "confirmed_at_ms", "age_bars"} <= set(row)
