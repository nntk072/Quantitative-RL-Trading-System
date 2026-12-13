"""Cross-language fixture for the entry-idea zone construction of ``native/decisioning``.

This covers ``features.context.entry_ideas._zone_contexts`` (NATIVE-DECISIONING item 5). The
committed ``tests/fixtures/parity/native/decisioning/entry_idea_zones_v1.json`` records, for each case, the
row, the side, the ideas and timeframes, and the zones that the Python reference returns. The
ideas and timeframes come from the public ``entry_idea_context`` on seeded random rows, plus
handcrafted cases for the PO3 gap branch, the timeframe defaults, the refusals and the M1 prefix
rules. This module regenerates the file from the Python reference and requires exact equality.
The Rust crate replays the same file in ``native/decisioning/tests/entry_idea_zones.rs``.

Cell encoding: ``null`` is a missing value (None or NaN), ``"invalid"`` is a non-numeric value,
``"inf"`` and ``"-inf"`` are infinities, and any JSON number is a float. A JSON array is a
duplicate-column value. A case is ``refused`` when the reference raises: an infinite PO3 value
raises OverflowError, and an unknown idea reached through a timeframe raises KeyError.

Recorded divergence: a PO3 time or origin outside ``i64`` is refused natively. The reference keeps
the arbitrary-precision integer; ``test_python_reference_keeps_time_beyond_i64_that_native_refuses``
pins that behaviour. No such value is written into the fixture.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_IDEA_ZONES=1`` to rewrite the file after an
intentional change to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import TRADE_SETUP_IDEAS
from features.context.entry_ideas import _zone_contexts, entry_idea_context

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "entry_idea_zones_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_IDEA_ZONES"
SEED = 0x5152_4C44_0007_0001
RANDOM_ROWS = 90
TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
SIDES = (("long", "bull", 1), ("short", "bear", -1))
_NOT_A_NUMBER = "not-a-number"
_TIME_BASE_NS = 1_600_000_000_000_000_000
_PREFIXES = ("", *(f"{timeframe}_" for timeframe in TIMEFRAMES))
_CODES: tuple[float, ...] = (
    1.0,
    3.0,
    5.0,
    10.0,
    15.0,
    30.0,
    60.0,
    240.0,
    1440.0,
    0.0,
    2.0,
    7.5,
    -3.0,
)


def _columns() -> list[tuple[str, str]]:
    """Feature columns that the zone and idea logic reads, each with its value kind."""
    columns: list[tuple[str, str]] = []
    for idea in TRADE_SETUP_IDEAS:
        for side, _source, _direction in SIDES:
            columns.append((f"entry_idea_{idea}_{side}", "flag"))
    for side, source, _direction in SIDES:
        for prefix in _PREFIXES:
            for stem in (f"ob_{source}", f"fvg_{source}", f"ifvg_{source}"):
                columns.append((f"{prefix}{stem}_active", "flag"))
                columns.append((f"{prefix}{stem}_low", "price"))
                columns.append((f"{prefix}{stem}_high", "price"))
            for suffix in (
                f"ob_{source}_retest",
                f"fvg_retest_{source}",
                f"ifvg_retest_{source}",
                f"ifvg_{source}_confirmed",
                f"standard_deviation_entry_{side}",
            ):
                columns.append((f"{prefix}{suffix}", "flag"))
            columns.append((f"{prefix}po3_distribution_direction", "direction"))
            columns.append((f"{prefix}po3_distribution", "flag"))
            columns.append((f"{prefix}po3_distribution_after_ifvg", "flag"))
            columns.append((f"{prefix}ifvg_{source}_active", "flag"))
        columns.append((f"ifvg_{source}_confirmation_tf_code", "code"))
    columns.extend(
        [
            ("po3_ifvg_confirmation_tf_code", "code"),
            ("po3_ifvg_low", "price"),
            ("po3_ifvg_high", "price"),
            ("po3_ifvg_time_ns", "time"),
            ("po3_ifvg_fvg_origin_time_ns", "time"),
        ]
    )
    return columns


def _pick(rng: np.random.Generator, options: tuple[Any, ...], weights: tuple[float, ...]) -> Any:
    probabilities = np.asarray(weights, dtype=float)
    return options[int(rng.choice(len(options), p=probabilities / probabilities.sum()))]


def _price(rng: np.random.Generator) -> Any:
    roll = rng.random()
    if roll < 0.85:
        return float(rng.uniform(90.0, 110.0))
    if roll < 0.89:
        return None
    if roll < 0.92:
        return float("nan")
    if roll < 0.95:
        return _NOT_A_NUMBER
    return float("inf")


def _time(rng: np.random.Generator) -> Any:
    roll = rng.random()
    if roll < 0.85:
        return float(rng.integers(_TIME_BASE_NS, _TIME_BASE_NS + 300_000_000_000_000_000))
    if roll < 0.90:
        return None
    if roll < 0.93:
        return float("nan")
    if roll < 0.96:
        return _NOT_A_NUMBER
    return float("inf")


def _value(rng: np.random.Generator, kind: str) -> Any:
    if kind == "flag":
        return _pick(
            rng,
            (1.0, 0.0, -1.0, 2.5, float("nan"), None, _NOT_A_NUMBER, float("inf")),
            (0.34, 0.12, 0.08, 0.08, 0.05, 0.05, 0.05, 0.05),
        )
    if kind == "direction":
        return _pick(
            rng,
            (1.0, -1.0, 0.0, float("nan"), None, _NOT_A_NUMBER, 2.0),
            (0.3, 0.3, 0.08, 0.06, 0.06, 0.05, 0.15),
        )
    if kind == "code":
        codes: tuple[Any, ...] = (*_CODES, float("nan"), None, _NOT_A_NUMBER)
        return _pick(rng, codes, (1.0,) * len(codes))
    if kind == "price":
        return _price(rng)
    if kind == "time":
        return _time(rng)
    raise ValueError(kind)


def _random_row(rng: np.random.Generator) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for name, kind in _columns():
        if rng.random() < 0.5:
            continue
        value = _value(rng, kind)
        if rng.random() < 0.12:
            value = [value, _value(rng, kind)]
        row[name] = value
    return row


def _random_rows() -> list[dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    return [_random_row(rng) for _ in range(RANDOM_ROWS)]


def _series(row: dict[str, Any]) -> pd.Series:
    """A pandas row with duplicate-column values expanded, as the reference reads it."""
    names: list[str] = []
    values: list[Any] = []
    for name, value in row.items():
        for item in value if isinstance(value, list) else [value]:
            names.append(name)
            values.append(item)
    return pd.Series(values, index=names, dtype=object)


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


def _normalize(zone: dict[str, Any]) -> dict[str, Any]:
    return {
        "idea": zone["idea"],
        "family": zone["family"],
        "timeframe": zone["timeframe"],
        "side": zone["side"],
        "low": zone["low"],
        "high": zone["high"],
        "start_time_ns": zone.get("start_time_ns"),
    }


def _case(
    row: dict[str, Any],
    side: str,
    ideas: list[str],
    timeframes: dict[str, list[str]],
) -> dict[str, Any]:
    try:
        zones: list[dict[str, Any]] | None = [
            _normalize(zone) for zone in _zone_contexts(_series(row), ideas, timeframes, side)
        ]
    except (KeyError, OverflowError):
        zones = None
    return {
        "row": _encode_row(row),
        "side": side,
        "ideas": ideas,
        "timeframes": timeframes,
        "refused": zones is None,
        "zones": zones,
    }


def _random_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for row in _random_rows():
        for side, _source, direction in SIDES:
            context = entry_idea_context(_series(row), direction)
            ideas = list(context["ideas"])
            timeframes = {idea: list(values) for idea, values in context["timeframes"].items()}
            cases.append(_case(row, side, ideas, timeframes))
    return cases


def _po3_row(code: Any, low: Any = 100.0, high: Any = 105.0, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "po3_ifvg_confirmation_tf_code": code,
        "po3_ifvg_low": low,
        "po3_ifvg_high": high,
        "po3_ifvg_time_ns": 1.7e18,
        "po3_ifvg_fvg_origin_time_ns": 1.69e18,
        # A generic M5 source, so that the fall-through path is observable.
        "M5_fvg_bull_active": 1.0,
        "M5_fvg_bull_low": 100.0,
        "M5_fvg_bull_high": 104.0,
        "M5_fvg_bear_active": 1.0,
        "M5_fvg_bear_low": 100.0,
        "M5_fvg_bear_high": 104.0,
    }
    row.update(extra)
    return row


def _every_column_active() -> dict[str, Any]:
    """A row where every flag is 1.0 and every price pair is 100.0 to 110.0."""
    row: dict[str, Any] = {}
    for name, kind in _columns():
        if kind == "flag":
            row[name] = 1.0
        elif kind == "price":
            row[name] = 100.0 if name.endswith("_low") else 110.0
    return row


def _handcrafted_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    everything = _every_column_active()
    po3_timeframes = {"po3": ["M5"]}
    for side, source, _direction in SIDES:
        for code in (*_CODES, float("nan"), None, _NOT_A_NUMBER):
            cases.append(_case(_po3_row(code), side, ["po3"], po3_timeframes))
        for row in (
            _po3_row(5.0, low=106.0),
            _po3_row(5.0, low=float("inf")),
            _po3_row(5.0, high=None),
            _po3_row(5.0, low=_NOT_A_NUMBER),
            _po3_row(5.0, po3_ifvg_fvg_origin_time_ns=None),
            _po3_row(5.0, po3_ifvg_fvg_origin_time_ns=_NOT_A_NUMBER),
            _po3_row(5.0, po3_ifvg_time_ns=None),
            _po3_row(5.0, po3_ifvg_time_ns=_NOT_A_NUMBER),
            _po3_row(5.0, po3_ifvg_time_ns=[1.7e18, 1.7e18]),
            _po3_row(5.0, po3_ifvg_time_ns=[1.7e18, None]),
            _po3_row(float("nan"), po3_ifvg_confirmation_tf_code=float("nan")),
        ):
            cases.append(_case(row, side, ["po3"], po3_timeframes))
        # Infinite PO3 values raise in the reference, so they refuse only when PO3 is evaluated.
        cases.append(_case(_po3_row(float("inf")), side, ["po3"], po3_timeframes))
        cases.append(
            _case(_po3_row(5.0, po3_ifvg_time_ns=float("inf")), side, ["po3"], po3_timeframes)
        )
        cases.append(
            _case(
                _po3_row(5.0, po3_ifvg_fvg_origin_time_ns=float("inf")),
                side,
                ["po3"],
                po3_timeframes,
            )
        )
        cases.append(_case(_po3_row(float("inf")), side, ["order_block"], {"order_block": ["M5"]}))
        cases.append(_case(_po3_row(float("inf")), side, [], {}))
        cases.append(
            _case(
                {**everything, "po3_ifvg_confirmation_tf_code": 5.0},
                side,
                list(TRADE_SETUP_IDEAS),
                {idea: list(TIMEFRAMES) for idea in TRADE_SETUP_IDEAS},
            )
        )
        cases.append(_case(everything, side, list(TRADE_SETUP_IDEAS), {}))
        cases.append(_case(everything, side, list(TRADE_SETUP_IDEAS), {"po3": ["m5", "M5"]}))
        cases.append(_case(everything, side, ["order_block"], {"order_block": ["m5"]}))
        cases.append(_case(everything, side, ["ifvg_retest"], {"ifvg_retest": ["M1"]}))
        cases.append(_case(everything, side, ["fvg_retest"], {"fvg_retest": ["M1", "H4"]}))
        cases.append(
            _case(everything, side, ["standard_deviation"], {"standard_deviation": ["M1"]})
        )
        cases.append(_case({}, side, ["order_block"], {}))
        cases.append(_case({}, side, ["order_block"], {"order_block": []}))
        cases.append(_case(everything, side, ["bogus"], {"bogus": ["M1"]}))
        cases.append(_case(everything, side, ["bogus"], {"bogus": []}))
        cases.append(_case(everything, side, ["bogus"], {}))
        cases.append(
            _case(
                {
                    f"M1_ob_{source}_active": 1.0,
                    f"M1_ob_{source}_low": [100.0, 101.0],
                    f"M1_ob_{source}_high": [110.0],
                    f"ob_{source}_active": [0.0, 2.0],
                    f"ob_{source}_low": 100.0,
                    f"ob_{source}_high": 100.0,
                    f"M3_ob_{source}_active": 1.0,
                    f"M3_ob_{source}_low": 120.0,
                    f"M3_ob_{source}_high": float("inf"),
                    f"M10_ob_{source}_active": 1.0,
                    f"M10_ob_{source}_low": float("nan"),
                    f"M10_ob_{source}_high": 130.0,
                },
                side,
                ["order_block"],
                {"order_block": ["M1", "M3", "M10"]},
            )
        )
    return cases


def _document() -> dict[str, Any]:
    return {
        "schema_version": "native_entry_idea_zones.v1",
        "semantics_version": "native-decisioning.entry-idea-zones.v1",
        "generator": "tests/integration/parity/test_native_entry_idea_zones_fixture.py",
        "seed": SEED,
        "cases": _random_cases() + _handcrafted_cases(),
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_public_entry_idea_context_zones_are_the_zone_construction() -> None:
    for row in _random_rows():
        for _side, _source, direction in SIDES:
            series = _series(row)
            context = entry_idea_context(series, direction)
            public = entry_idea_context(series, direction, include_zones=True)["zones"]
            try:
                private = _zone_contexts(
                    series,
                    list(context["ideas"]),
                    {idea: list(values) for idea, values in context["timeframes"].items()},
                    "long" if direction == 1 else "short",
                )
            except OverflowError:
                continue
            assert [_normalize(zone) for zone in public] == [_normalize(zone) for zone in private]


def test_fixture_covers_the_po3_gap_refusals_and_the_defaults() -> None:
    cases = _document()["cases"]
    zones = [zone for case in cases if case["zones"] for zone in case["zones"]]
    assert any(zone["idea"] == "po3" and zone["start_time_ns"] is not None for zone in zones)
    assert any(zone["idea"] == "po3" and zone["start_time_ns"] is None for zone in zones)
    assert any(zone["idea"] == "order_block" and zone["timeframe"] == "M1" for zone in zones)
    assert sum(1 for case in cases if case["refused"]) >= 6
    assert sum(1 for case in cases if case["ideas"]) > RANDOM_ROWS


def test_python_reference_raises_overflow_for_an_infinite_po3_time() -> None:
    row = _po3_row(5.0, po3_ifvg_time_ns=float("inf"))
    try:
        _zone_contexts(_series(row), ["po3"], {"po3": ["M5"]}, "long")
    except OverflowError:
        return
    raise AssertionError("an infinite PO3 time must raise OverflowError in the reference")


def test_python_reference_keeps_time_beyond_i64_that_native_refuses() -> None:
    # Recorded divergence: the native step refuses a PO3 time outside the i64 nanosecond range.
    # The reference keeps the arbitrary-precision integer and returns the zone.
    row = _po3_row(5.0, po3_ifvg_time_ns=1e30)
    zones = _zone_contexts(_series(row), ["po3"], {"po3": ["M5"]}, "long")
    confirmation = [zone for zone in zones if zone["family"] == "ifvg"]
    assert confirmation[0]["start_time_ns"] == int(1e30) > 2**63
