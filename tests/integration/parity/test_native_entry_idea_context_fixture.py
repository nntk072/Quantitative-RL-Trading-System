"""Cross-language fixture for the entry-idea context of ``native/decisioning``.

This covers ``features.context.entry_ideas.entry_idea_context`` with ``include_zones`` off
(NATIVE-DECISIONING item 5): the active ideas, their source timeframes, the stop-timeframe floor,
the standard-deviation timeframes and the gap reactions. The committed
``tests/fixtures/parity/native/decisioning/entry_idea_context_v1.json`` records, for each case, the row, the
signed direction, and the context that the Python reference returns, or ``refused`` when the
reference raises. The Rust crate replays the same file in
``native/decisioning/tests/entry_idea_context.rs``.

The row model and the random-row generator are shared with the zone fixture
(``test_native_entry_idea_zones_fixture``), so both fixtures read the same column kinds. Cell
encoding is that of the zone fixture: ``null`` is a missing value, ``"invalid"`` is a non-numeric
value, ``"inf"`` and ``"-inf"`` are infinities, and any JSON number is a float. A JSON array is a
duplicate-column value.

A case is ``refused`` when the reference raises OverflowError: an infinite IFVG confirmation code
is converted with ``int(float(...))`` only when the IFVG confirmation is active.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_IDEA_CONTEXT=1`` to rewrite the file after an
intentional change to the Python reference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from features.context.entry_ideas import entry_idea_context
from tests.integration.parity.test_native_entry_idea_zones_fixture import (
    _CODES,
    _encode_row,
    _every_column_active,
    _random_row,
    _series,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "entry_idea_context_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_IDEA_CONTEXT"
SEED = 0x5152_4C44_0008_0001
RANDOM_ROWS = 120
DIRECTIONS = (1, -1)
TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
_NOT_A_NUMBER = "not-a-number"


def _random_rows() -> list[dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    return [_random_row(rng) for _ in range(RANDOM_ROWS)]


def _result(row: dict[str, Any], direction: int) -> dict[str, Any]:
    """The reference's context for one row and direction, or a refusal marker."""
    try:
        context = entry_idea_context(_series(row), direction)
    except OverflowError:
        return {"refused": True, "result": None}
    return {
        "refused": False,
        "result": {
            "ideas": list(context["ideas"]),
            "timeframes": {idea: list(values) for idea, values in context["timeframes"].items()},
            "stop_timeframe_floor": context["stop_timeframe_floor"],
            "standard_deviation_timeframes": list(context["standard_deviation_timeframes"]),
            "gap_reactions": {
                label: list(values) for label, values in context["gap_reactions"].items()
            },
        },
    }


def _case(row: dict[str, Any], direction: int) -> dict[str, Any]:
    return {"row": _encode_row(row), "direction": direction, **_result(row, direction)}


def _random_cases() -> list[dict[str, Any]]:
    return [_case(row, direction) for row in _random_rows() for direction in DIRECTIONS]


def _ifvg_row(side: str, code: Any, confirmed: Any = 1.0) -> dict[str, Any]:
    """A row with one confirmed IFVG on a side, its confirmation code, and a live M5 FVG retest."""
    return {
        f"ifvg_{side}_confirmed": confirmed,
        f"ifvg_{side}_confirmation_tf_code": code,
        f"entry_idea_ifvg_unretested_{'long' if side == 'bull' else 'short'}": 1.0,
        f"M5_fvg_retest_{side}": 1.0,
    }


def _handcrafted_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    everything = _every_column_active()
    # Directions that are not a side: the reference returns the empty context.
    for direction in (0, 2, -2):
        cases.append(_case(everything, direction))
    cases.append(_case({}, 0))
    # Every column active on both sides: all ideas, every timeframe, the highest floor.
    for direction in DIRECTIONS:
        cases.append(_case(everything, direction))
    # The confirmation code of a confirmed IFVG, over every catalog code and the failure forms.
    for side, direction in (("bull", 1), ("bear", -1)):
        for code in (*_CODES, None, float("nan"), _NOT_A_NUMBER):
            cases.append(_case(_ifvg_row(side, code), direction))
        # A confirmation that is inactive never reads its code, so an infinite code is accepted.
        cases.append(_case(_ifvg_row(side, float("inf"), confirmed=0.0), direction))
        # An infinite code refuses only with an active confirmation.
        cases.append(_case(_ifvg_row(side, float("inf")), direction))
        cases.append(_case(_ifvg_row(side, float("-inf")), direction))
        # A finite code outside i64 matches no timeframe and is not zero.
        cases.append(_case(_ifvg_row(side, 1e30), direction))
        cases.append(_case(_ifvg_row(side, -1e30), direction))
        # A duplicate code takes its first present value.
        cases.append(_case(_ifvg_row(side, [None, 60.0, 5.0]), direction))
        cases.append(_case(_ifvg_row(side, [_NOT_A_NUMBER, 5.0]), direction))
    # PO3 distribution: direction agreement, the armed gate, and the active gap, per timeframe.
    for direction in DIRECTIONS:
        side = "long" if direction == 1 else "short"
        sign = 1.0 if direction == 1 else -1.0
        gap = "bull" if direction == 1 else "bear"
        for prefix in ("", *(f"{tf}_" for tf in TIMEFRAMES)):
            for agree in (sign, -sign, 0.0, float("inf"), [sign, -sign]):
                cases.append(
                    _case(
                        {
                            f"entry_idea_po3_{side}": 1.0,
                            f"{prefix}po3_distribution_direction": agree,
                            f"{prefix}po3_distribution_after_ifvg": 1.0,
                            f"{prefix}ifvg_{gap}_active": 1.0,
                        },
                        direction,
                    )
                )
            # Without the armed gate the direction is not read.
            cases.append(
                _case(
                    {
                        f"entry_idea_po3_{side}": 1.0,
                        f"{prefix}po3_distribution_direction": sign,
                        f"{prefix}ifvg_{gap}_active": 1.0,
                    },
                    direction,
                )
            )
    # Timeframe defaults, the M10 and M1 prefix boundary, and the rank-ordered standard deviation.
    for direction in DIRECTIONS:
        side = "long" if direction == 1 else "short"
        source = "bull" if direction == 1 else "bear"
        cases.append(_case({f"entry_idea_order_block_{side}": 1.0}, direction))
        cases.append(
            _case({f"entry_idea_order_block_{side}": 1.0, f"ob_{source}_retest": 0.0}, direction)
        )
        cases.append(
            _case(
                {
                    f"entry_idea_standard_deviation_{side}": 1.0,
                    f"standard_deviation_entry_{side}": 1.0,
                    f"H4_standard_deviation_entry_{side}": 1.0,
                    f"M15_standard_deviation_entry_{side}": 1.0,
                    f"M1_standard_deviation_entry_{side}": 1.0,
                    f"M10_standard_deviation_entry_{side}": 1.0,
                    f"D1_standard_deviation_entry_{side}": 1.0,
                },
                direction,
            )
        )
        cases.append(
            _case(
                {
                    f"entry_idea_fvg_retest_{side}": 1.0,
                    f"M10_fvg_retest_{source}": 1.0,
                    f"M1_fvg_retest_{source}": 1.0,
                    f"fvg_retest_{source}": 0.0,
                    f"M3_fvg_retest_{source}": 2.0,
                },
                direction,
            )
        )
        cases.append(
            _case(
                {
                    f"entry_idea_ifvg_retest_{side}": 1.0,
                    f"H1_ifvg_retest_{source}": 1.0,
                    f"ifvg_retest_{source}": 1.0,
                    f"M5_ifvg_retest_{source}": 1.0,
                },
                direction,
            )
        )
        # A bare-name active idea with a lower-case-free prefix lands on M1; a gap reaction from
        # the same columns is reported under its label.
        cases.append(
            _case(
                {
                    f"entry_idea_ifvg_unretested_{side}": 1.0,
                    f"ifvg_{source}_confirmed": 1.0,
                    f"ifvg_{source}_confirmation_tf_code": 0.0,
                },
                direction,
            )
        )
        # The idea with a zero-valued flag is not active, even when its source is.
        cases.append(
            _case({f"entry_idea_po3_{side}": 0.0, f"M5_fvg_retest_{source}": 1.0}, direction)
        )
        cases.append(_case({f"entry_idea_fvg_retest_{side}": float("nan")}, direction))
    cases.append(_case({}, 1))
    cases.append(_case({}, -1))
    return cases


def _document() -> dict[str, Any]:
    return {
        "schema_version": "native_entry_idea_context.v1",
        "semantics_version": "native-decisioning.entry-idea-context.v1",
        "generator": "tests/integration/parity/test_native_entry_idea_context_fixture.py",
        "seed": SEED,
        "cases": _random_cases() + _handcrafted_cases(),
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_the_context_branches() -> None:
    cases = _document()["cases"]
    results = [case["result"] for case in cases if case["result"] is not None]
    # Four handcrafted refusals: an active infinite or negative-infinite code on each side.
    assert sum(1 for case in cases if case["refused"]) >= 4
    assert any(result["ideas"] for result in results)
    assert any(result["stop_timeframe_floor"] != "M1" for result in results)
    assert any("IFVG" in result["gap_reactions"] for result in results)
    assert any("FVG" in result["gap_reactions"] for result in results)
    assert any(
        len(result["standard_deviation_timeframes"]) >= 2
        and result["standard_deviation_timeframes"]
        != sorted(result["standard_deviation_timeframes"])
        for result in results
    )
    assert any("M1" in values for result in results for values in result["timeframes"].values())
    assert any(
        case["direction"] not in DIRECTIONS and case["result"]["ideas"] == []
        for case in cases
        if case["result"] is not None
    )


def test_refusal_needs_an_active_infinite_confirmation_code() -> None:
    try:
        entry_idea_context(_series(_ifvg_row("bull", float("inf"))), 1)
    except OverflowError:
        pass
    else:
        raise AssertionError("an active infinite IFVG code must raise OverflowError")
    # The inactive confirmation never reads its code, so the infinite value is accepted.
    context = entry_idea_context(_series(_ifvg_row("bull", float("inf"), confirmed=0.0)), 1)
    assert "IFVG" not in context["gap_reactions"]


def test_python_reference_treats_a_code_beyond_i64_as_no_timeframe() -> None:
    # A finite code outside the catalog matches no timeframe and is not zero, so no M1 is added
    # to the IFVG gap reaction (the row carries no IFVG retest column).
    context = entry_idea_context(_series(_ifvg_row("bull", 1e30)), 1)
    assert "IFVG" not in context["gap_reactions"]
    assert context["timeframes"]["ifvg_unretested"] == ["M1"]
