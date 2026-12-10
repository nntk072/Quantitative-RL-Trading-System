"""Cross-language fixture for the candidate-slot zone and signal quality of ``native/decisioning``.

This covers the resolutions of ``simulation.environment.candidate_geometry_observation`` that read the
feature row: ``_source_zone`` (with ``_standard_deviation_zone`` and ``_select_zone``) and the signal quality
``_finite(row.get("entry_idea_<idea>_<timeframe>_<side>", nan))`` (NATIVE-DECISIONING item 5). The committed
``tests/fixtures/parity/native/decisioning/candidate_resolution_v1.json`` records seeded random feature rows and, for each
row and each trade-setup candidate, the zone and the signal quality that the reference returns, or
``refused`` when the reference raises OverflowError.

Rows are scalar-only: each column name appears once, so no duplicate-column value is recorded here (the
duplicate-column behaviour of the zone construction is pinned by the zone fixture). The observation builder
passes the entry-idea context of each direction to ``_source_zone``; this module does the same, and falls
back to ``None`` (so ``_source_zone`` computes its own context) when the precomputed one refuses.

Cell encoding is that of the zone fixture: ``null`` is missing, ``"invalid"`` is non-numeric, ``"inf"`` and
``"-inf"`` are infinities, and any JSON number is a float.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_CANDIDATE_RESOLUTION=1`` to rewrite the file after an intentional
change to the Python reference.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import TRADE_SETUP_CANDIDATES, TRADE_SETUP_CATEGORY_COUNT
from features.context.entry_ideas import entry_idea_context
from simulation.environment import candidate_geometry_observation as geometry
from tests.integration.parity.test_native_entry_idea_zones_fixture import (
    TIMEFRAMES,
    _encode_cell,
    _value,
)
from tests.integration.parity.test_native_entry_idea_zones_fixture import (
    _columns as zone_columns,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "candidate_resolution_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_CANDIDATE_RESOLUTION"
SEED = 0x5152_4C44_000B_0001
RANDOM_ROWS = 60
SIDES = ("long", "short")
PREFIXES = ("", *(f"{timeframe}_" for timeframe in TIMEFRAMES[1:]))


def _columns() -> list[tuple[str, str]]:
    """Unique feature columns: the zone fixture's columns, the timeframe-scoped entry-idea signals and the
    standard-deviation bands.
    """
    names: dict[str, str] = {}
    for name, kind in zone_columns():
        names.setdefault(name, kind)
    for timeframe in TIMEFRAMES:
        for side in SIDES:
            for idea in (
                "po3",
                "order_block",
                "standard_deviation",
                "fvg_retest",
                "ifvg_retest",
                "ifvg_unretested",
            ):
                names.setdefault(f"entry_idea_{idea}_{timeframe}_{side}", "flag")
    for prefix in PREFIXES:
        names.setdefault(f"{prefix}standard_deviation_band_low", "price")
        names.setdefault(f"{prefix}standard_deviation_band_high", "price")
    return list(names.items())


def _row(rng: np.random.Generator) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = []
    for name, kind in _columns():
        if rng.random() < 0.5:
            continue
        values.append((name, _value(rng, kind)))
    return values


def _series(values: list[tuple[str, Any]]) -> pd.Series:
    return pd.Series(
        [value for _, value in values], index=[name for name, _ in values], dtype=object
    )


def _encode_float(value: float) -> float:
    return float(value)


def _case(
    row_index: int, candidate_id: int, series: pd.Series, contexts: dict[int, Any]
) -> dict[str, Any]:
    candidate = TRADE_SETUP_CANDIDATES[candidate_id]
    direction = int(candidate.direction)
    side = "long" if direction == 1 else "short"
    signal = geometry._finite(
        series.get(f"entry_idea_{candidate.idea}_{candidate.setup_timeframe}_{side}", np.nan)
    )
    context = contexts.get(direction)
    try:
        zone = geometry._source_zone(series, candidate, context)
    except OverflowError:
        return {
            "row": row_index,
            "candidate_id": candidate_id,
            "idea": candidate.idea,
            "timeframe": candidate.setup_timeframe,
            "direction": direction,
            "refused": True,
            "zone": None,
            "signal_quality": None,
        }
    return {
        "row": row_index,
        "candidate_id": candidate_id,
        "idea": candidate.idea,
        "timeframe": candidate.setup_timeframe,
        "direction": direction,
        "refused": False,
        "zone": None if zone is None else [_encode_float(zone[0]), _encode_float(zone[1])],
        "signal_quality": None if signal is None else _encode_float(signal),
    }


def _refusing_rows() -> list[list[tuple[str, Any]]]:
    """Rows whose confirmed IFVG carries an infinite confirmation code on one side: the reference raises
    OverflowError in the entry-idea context for that side, so the zone of its non-standard-deviation
    candidates is refused.
    """
    rows: list[list[tuple[str, Any]]] = []
    for side, source in (("long", "bull"), ("short", "bear")):
        rows.append(
            [
                (f"entry_idea_ifvg_unretested_{side}", 1.0),
                (f"ifvg_{source}_confirmed", 1.0),
                (f"ifvg_{source}_confirmation_tf_code", float("inf")),
                (f"M5_fvg_retest_{source}", 1.0),
            ]
        )
    return rows


SELECT_IDEAS = ("po3", "order_block", "fvg_retest")
SELECT_FAMILIES = {"po3": ("fvg", "ifvg"), "order_block": ("ob",), "fvg_retest": ("fvg",)}
START_TIMES = (None, 0, 1_700_000_000_000_000_000, 1_700_000_000_000_000_060)


def _select_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Zone lists of one row-free selection, each with the reference's `_select_zone` result. These exercise
    the ordering by start time and bounds and the IFVG preference for PO3, which scalar rows cannot.
    """
    cases: list[dict[str, Any]] = []
    for _ in range(400):
        base_idea = SELECT_IDEAS[int(rng.integers(0, len(SELECT_IDEAS)))]
        base_timeframe = str(rng.choice(["M1", "M5"]))
        zones: list[dict[str, Any]] = []
        for _ in range(int(rng.integers(0, 6))):
            idea = (
                base_idea
                if rng.random() < 0.75
                else SELECT_IDEAS[int(rng.integers(0, len(SELECT_IDEAS)))]
            )
            family_choices = SELECT_FAMILIES[idea]
            family = family_choices[int(rng.integers(0, len(family_choices)))]
            low = float(rng.choice([99.5, 100.0, 101.0]))
            high = low + float(rng.choice([0.0, 1.0, 2.0]))
            zone: dict[str, Any] = {
                "idea": idea,
                "family": family,
                "timeframe": base_timeframe
                if rng.random() < 0.75
                else str(rng.choice(["M1", "M5"])),
                "side": "bull",
                "low": low,
                "high": high,
            }
            start = START_TIMES[int(rng.integers(0, len(START_TIMES)))]
            if idea != "po3" or start is not None:
                zone["start_time_ns"] = start
            zones.append(zone)
        idea = (
            base_idea
            if rng.random() < 0.8
            else SELECT_IDEAS[int(rng.integers(0, len(SELECT_IDEAS)))]
        )
        timeframe = base_timeframe if rng.random() < 0.8 else str(rng.choice(["M1", "M5"]))
        expected = geometry._select_zone(zones, idea, timeframe)
        cases.append(
            {
                "zones": zones,
                "idea": idea,
                "timeframe": timeframe,
                "expected": None if expected is None else [float(expected[0]), float(expected[1])],
            }
        )
    return cases


def _document() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    rows: list[list[list[Any]]] = []
    cases: list[dict[str, Any]] = []
    row_values = [_row(rng) for _ in range(RANDOM_ROWS)] + _refusing_rows()
    for row_index, values in enumerate(row_values):
        rows.append([[name, _encode_cell(value)] for name, value in values])
        series = _series(values)
        contexts: dict[int, Any] = {}
        for direction in (1, -1):
            with contextlib.suppress(OverflowError):
                contexts[direction] = entry_idea_context(series, direction, include_zones=True)
        for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT):
            cases.append(_case(row_index, candidate_id, series, contexts))
    return {
        "schema_version": "native_candidate_resolution.v1",
        "semantics_version": "native-decisioning.candidate-resolution.v1",
        "generator": "tests/integration/parity/test_native_candidate_resolution_fixture.py",
        "seed": SEED,
        "rows": rows,
        "cases": cases,
        "select_cases": _select_cases(np.random.default_rng(SEED + 1)),
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_select_cases_cover_start_time_ordering_and_the_ifvg_preference() -> None:
    selections = _document()["select_cases"]
    assert sum(1 for case in selections if case["expected"] is not None) >= 80
    ordered = [
        case
        for case in selections
        if sum(
            1
            for zone in case["zones"]
            if zone["idea"] == case["idea"] and zone["timeframe"] == case["timeframe"]
        )
        >= 2
    ]
    assert len(ordered) >= 60
    assert any(
        case["idea"] == "po3" and any(zone["family"] == "ifvg" for zone in case["zones"])
        for case in selections
    )


def test_fixture_covers_zones_standard_deviation_signals_and_refusals() -> None:
    cases = _document()["cases"]
    live = [case for case in cases if not case["refused"] and case["zone"] is not None]
    assert len(live) >= 100
    assert any(case["idea"] == "standard_deviation" and case["zone"] is not None for case in live)
    assert any(case["idea"] == "po3" and case["zone"] is not None for case in live)
    assert any(case["idea"] == "fvg_retest" and case["zone"] is not None for case in live)
    assert any(
        case["signal_quality"] is not None and case["signal_quality"] > 0.0 for case in cases
    )
    assert sum(1 for case in cases if case["refused"]) == 90
