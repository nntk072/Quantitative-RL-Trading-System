"""Python binding of the native decisioning contracts, replayed against the committed fixture.

The tests import ``qrl_native`` and skip unless its decisioning functions are present, for example
after ``cargo build -p qrl-native --offline`` with the library copied to a directory on
``PYTHONPATH`` as ``qrl_native.so``. Each expectation comes from the fixture that the Python
reference generated, so a passing run shows that the binding returns the reference's layouts,
gating outcomes, checkpoint decisions and candidate vectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

native = pytest.importorskip("qrl_native")
if not hasattr(native, "gate_overlay_direction"):
    pytest.skip("qrl_native lacks the decisioning binding", allow_module_level=True)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "decisioning_schema_v1.json"
)


@pytest.fixture(scope="module")
def fixture() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return loaded


def test_overlay_layouts_match_the_reference(fixture: dict[str, Any]) -> None:
    for entry in fixture["schemas"]["overlay"]:
        version, key, width, names = native.overlay_layout(**entry["flags"])
        assert (version, key, width, names) == (
            entry["version"],
            entry["key"],
            entry["width"],
            entry["names"],
        )


def test_trade_setup_layouts_match_the_reference(fixture: dict[str, Any]) -> None:
    for entry in fixture["schemas"]["trade_setup"]:
        version, key, width, names = native.trade_setup_layout(**entry["flags"])
        assert (version, key, width, names) == (
            entry["version"],
            entry["key"],
            entry["width"],
            entry["names"],
        )


def test_overlay_gate_reproduces_every_reference_tape_case(fixture: dict[str, Any]) -> None:
    replayed = 0
    for tape in fixture["overlay_gating_tapes"]:
        names = tape["names"]
        direction_offset = "direction" in names
        for case in tape["cases"]:
            raw = np.clip(np.asarray(case["action"], dtype=np.float32), -1.0, 1.0)
            unit = (0.5 * (raw + 1.0)).astype(np.float32)
            direction_unit = unit[names.index("direction")] if direction_offset else np.float32(0.5)
            got = native.gate_overlay_direction(
                case["entry_intensity_threshold"],
                case["direction_override_threshold"],
                direction_offset,
                case["has_feature_row"],
                float(unit[names.index("intensity")]),
                float(direction_unit),
                case["context_direction"],
            )
            assert got == (case["expected"]["discrete_action"], case["expected"]["reason"])
            replayed += 1
    assert replayed > 0


def test_checkpoint_identity_decisions_match_the_reference(fixture: dict[str, Any]) -> None:
    for case in fixture["checkpoint_identity_cases"]:
        expected = case["expected"]
        record = case["record"]
        try:
            native.verify_checkpoint_identity(
                record["width"],
                record["version"],
                record["layout_key"],
                expected["version"],
                expected["key"],
                expected["width"],
            )
            accepted = True
        except ValueError:
            accepted = False
        assert accepted is case["accept"], case["case"]


def test_legacy_opt_in_is_refused_explicitly_by_the_binding() -> None:
    with pytest.raises(ValueError, match="migration refused"):
        native.verify_checkpoint_identity(4, None, None, "overlay-action-v2", "5", 5, True)


def test_candidate_feature_vectors_match_the_reference(fixture: dict[str, Any]) -> None:
    for case in fixture["candidate_feature_tape"]:
        low, high = case["zone"]
        distances = case["distances"]
        scalars = [
            case["entry_price"],
            case["reference_price"],
            low,
            high,
            case["atr"],
            case["spread"],
            case["round_trip_cost"],
            *distances,
            case["ttl_fraction"],
            case["age_fraction"],
            case["session_fraction"],
            case["source_zone_width_atr"],
        ]
        got = native.candidate_feature_vector(
            case["direction"], case["entry_type"] == "limit", scalars
        )
        np.testing.assert_array_equal(
            np.asarray(got, dtype=np.float32),
            np.asarray(case["expected"], dtype=np.float32),
        )


def test_binding_refuses_invalid_inputs_with_value_errors() -> None:
    with pytest.raises(ValueError):
        native.gate_overlay_direction(float("nan"), 0.0, False, True, 0.9, 0.5, 1)
    with pytest.raises(ValueError):
        native.gate_overlay_direction(0.0, 0.0, True, True, float("nan"), 0.5, 1)
    with pytest.raises(ValueError):
        native.overlay_layout(has_simplex=True)
    with pytest.raises(ValueError):
        native.candidate_feature_vector(1, False, [1.0] * 14)
    with pytest.raises(ValueError):
        native.candidate_feature_vector(0, False, [1.0] * 15)


def test_observation_windows_are_verified_through_the_abi() -> None:
    window = native.ObservationWindow.from_columns(
        schema_id="account-state-v1",
        columns={
            "values": np.zeros((2, 6), dtype=np.float32),
            "mask": np.array([0, 1], dtype=np.uint8),
        },
    )
    assert native.verify_observation_window(window) == "account-state-v1"
