"""Cross-language fixture for the protective menus of ``native/decisioning`` (NATIVE-DECISIONING item 5).

This covers ``trading.orders.entries.place_strategy_order``, the stop menu, the target menu and
the geometry choice that they feed. The committed ``tests/fixtures/parity/native/decisioning/protective_menus_v1.json``
records, for each case, the inputs and the ``OrderGeometry`` fields that the reference returns,
or the ``ValueError`` it raises.

Strategy snapshot. ``place_strategy_order`` reads three things from its strategy object and nothing
else: ``sl_candidates(direction=, row=)`` (always), ``sl_reference(direction=, row=)`` (only when
``sl_candidates`` returns nothing, and only when the attribute exists) and ``manipulation_filter``
(read with ``getattr`` and default ``"against"``). ``targets.py`` and ``selection.py`` do not read the
strategy. The snapshot records the values those reads return, and a stub strategy returns them. No
live run or market data is needed.

Row encoding. ``null`` is a missing value (None or NaN), ``"invalid"`` is a non-numeric value,
``"inf"`` and ``"-inf"`` are infinities, and a JSON number is a float. ``*_confirmed_at`` stamps are
whole-second epoch nanoseconds, written as JSON integers. The reference reads them as timestamps; the
port reads them as exact nanoseconds carried in a float cell. ``row.decision_ns`` is the row's index
label as epoch nanoseconds, or ``null``.

Parameter encoding. ``"inf"``, ``"-inf"`` and ``"nan"`` are the non-finite floats. A
``tp_selections`` slot is ``null`` (disabled), a JSON integer (menu index) or a JSON float (continuous
or index, as the reference decides).

Recorded divergences, which the port refuses or fails closed where the reference does something
else: a non-integral or out-of-range confirmation stamp is skipped (the reference's float-to-Timestamp
rule is not pinned here); a confirmation stamp that is a non-numeric value on a selected target is
refused; and the provenance ``sl_candidate_audit`` is not ported (it does not feed the geometry).

Set ``QRL_REGENERATE_NATIVE_DECISIONING_PROTECTIVE_MENUS=1`` to rewrite the file after an intentional
change to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from features.context.swing_retracement import SWING_LEVELS, level_token
from trading.orders.entries import OrderGeometry, place_strategy_order
from trading.orders.timeframes import TIMEFRAME_ORDER

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "protective_menus_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_PROTECTIVE_MENUS"
SEED = 0x5152_4C44_000A_0001
RANDOM_CASES = 320
ENTRY = 100.0
BASE_DECISION_NS = 1_700_000_000_000_000_000
_SECOND_NS = 1_000_000_000

_SWEEP_PRICES = ("sweep_low_wick", "sweep_high_wick", "sweep_low_level", "sweep_high_level")
_SESSION_PRICES = (
    "london_low",
    "asian_low",
    "prev_day_low",
    "ctx_prev_day_low",
    "ctx_prev_week_low",
    "yesterday_low",
    "lastweek_low",
    "london_high",
    "asian_high",
    "prev_day_high",
    "ctx_prev_day_high",
    "ctx_prev_week_high",
    "yesterday_high",
    "lastweek_high",
)
_SWING_PRICES = (
    "last_swing_low",
    "last_swing_high",
    "M5_last_swing_low",
    "M5_last_swing_high",
    "M15_last_swing_low",
    "M15_last_swing_high",
    "H1_last_swing_low",
    "H1_last_swing_high",
)
_OB_PRICES = ("ob_bull_low", "ob_bear_high", "M5_ob_bull_low", "M15_ob_bear_high", "H1_ob_bull_low")
_GAP_PRICES = (
    "ifvg_bear_low",
    "fvg_bear_low",
    "M5_fvg_bear_low",
    "M15_ifvg_bear_low",
    "ifvg_bull_high",
    "fvg_bull_high",
    "M5_fvg_bull_high",
    "H1_ifvg_bull_high",
)
_DEVIATION_PRICES = tuple(
    name
    for level in SWING_LEVELS
    for name in (
        f"standard_deviation_level_{level_token(level)}_price",
        f"M5_standard_deviation_level_{level_token(level)}_price",
    )
)
_SCHEMA_PRICES = tuple(
    f"{tf}_swing_{side}_candidate_{slot}"
    for tf in ("M5", "H1")
    for side in ("low", "high")
    for slot in (1, 2, 3)
)
_FLAGS = (
    "sweep_low",
    "sweep_high",
    "ob_bull_active",
    "ob_bear_active",
    "M5_ob_bull_active",
    "M15_ob_bear_active",
    "H1_ob_bull_active",
    "smt_bullish",
    "smt_bearish",
    "M5_smt_bullish",
    "M15_smt_bearish",
    "H1_smt_bearish",
    "po3_manipulation_active",
    "po3_manipulation_end",
)
_TIME_BASED_NAMES = (
    *_SESSION_PRICES,
    *_SWING_PRICES,
    *_OB_PRICES,
    *_GAP_PRICES,
)
_IDEAS = ("standard_deviation", "order_block", "po3", "fvg_retest")


def _price(rng: random.Random) -> float:
    return ENTRY + round(rng.uniform(-9.0, 9.0) * 4) / 4


def _maybe_bad(rng: random.Random, value: Any) -> Any:
    roll = rng.random()
    if roll < 0.03:
        return None
    if roll < 0.04:
        return "invalid"
    if roll < 0.045:
        return float("inf")
    if roll < 0.05:
        return float("-inf")
    return value


def _stamp(rng: random.Random, decision_ns: int) -> Any:
    roll = rng.random()
    if roll < 0.03:
        return "invalid"
    if roll < 0.06:
        return None
    base_second = decision_ns // _SECOND_NS
    return pd.Timestamp((base_second + rng.randint(-40, 40)) * _SECOND_NS)


def _columns(rng: random.Random, decision_ns: int) -> list[tuple[str, Any]]:
    """Random feature columns; a name appears at most once and keeps its first position."""
    out: dict[str, Any] = {}
    for name in (*_SWEEP_PRICES, *_SESSION_PRICES, *_SWING_PRICES, *_OB_PRICES, *_GAP_PRICES):
        if rng.random() < 0.45:
            out[name] = _maybe_bad(rng, _price(rng))
    for name in (*_DEVIATION_PRICES, *_SCHEMA_PRICES):
        if rng.random() < 0.12:
            out[name] = _maybe_bad(rng, _price(rng))
    for name in _FLAGS:
        if rng.random() < 0.4:
            out[name] = _maybe_bad(rng, rng.choice([1.0, 1.0, 0.0, 2.0]))
    for name in _TIME_BASED_NAMES:
        if rng.random() < 0.25:
            out[f"{name}_confirmed_at"] = _stamp(rng, decision_ns)
    decision_ms = float(decision_ns // 1_000_000)
    for tf in ("M5", "H1"):
        for side in ("low", "high"):
            for slot in (1, 2, 3):
                prefix = f"{tf}_swing_{side}_candidate_{slot}"
                if rng.random() < 0.3:
                    pivot = decision_ms - rng.randint(0, 90_000)
                    confirmed = pivot + rng.randint(-20_000, 30_000)
                    out[f"{prefix}_pivot_time_ms"] = float(pivot)
                    out[f"{prefix}_confirmed_at_ms"] = float(confirmed)
                    out[f"{prefix}_age_bars"] = float(rng.randint(-1, 12))
    if rng.random() < 0.5:
        out["ema_21"] = _maybe_bad(rng, _price(rng))
    if rng.random() < 0.08:
        out["decision_at_ms"] = decision_ms
    return list(out.items())


def _strategy(rng: random.Random) -> dict[str, Any]:
    defined = rng.random() < 0.5
    value = _price(rng) if defined and rng.random() < 0.7 else None
    return {
        "sl_candidates": [[f"strat_{index}", _price(rng)] for index in range(rng.randint(0, 3))],
        "sl_reference_defined": defined,
        "sl_reference": value,
        "manipulation_filter": rng.choice(["against", "follow", "none", None]),
    }


def _params(rng: random.Random) -> dict[str, Any]:
    trade_setup = rng.choice(
        [
            None,
            None,
            {"idea": "standard_deviation", "setup_timeframe": rng.choice(["M1", "M5"])},
            {"idea": rng.choice(_IDEAS), "setup_timeframe": rng.choice(["M1", "M5", "M15"])},
        ]
    )
    return {
        "direction": rng.choice([1, -1]),
        "entry_price": ENTRY,
        "min_dist": rng.choice([0.0, 0.5, 1.0, 2.0]),
        "sl_fraction": rng.choice([0.0, 0.5, 1.0, 1.5, 3.0]),
        "tp_fraction": rng.choice([0.0, 0.25, 0.34, 0.5, 0.67, 1.0]),
        "exit_mode": rng.choice(["structural", "ema_21"]),
        "buffer_pts": rng.choice([0.0, 0.25, 0.5, 1.0]),
        "max_tp_distance": rng.choice([4.0, 8.0, 15.0, float("inf")]),
        "rr_bounds": rng.choice([None, (1.5, 5.0), (0.5, 2.0), (1.0, 1.0)]),
        "htf": rng.choice(
            [("M5", "M15", "H1"), ("M5", "H1"), ("M1", "M5", "M15", "H1", "D1"), ("M15",)]
        ),
        "entry_timeframe_floor": rng.choice(["M1", "M5", "M15"]),
        "standard_deviation_timeframes": rng.choice([None, ("M1",), ("M5",), ("M5", "M15")]),
        "trade_setup": trade_setup,
        "tp_selections": rng.choice(
            [
                None,
                None,
                (0, 1, 2),
                (None, 1, 2),
                (0.3, 0.7, None),
                (1.0, None, 0.5),
                (3, -1, 0.9),
                (None, None, None),
                (2.0, 0.5, 0.0),
            ]
        ),
        "tp_z": rng.choice([None, None, (0.5, -0.5), (-1.0, 2.0), (0.0, 0.0)]),
        "allow_multi_tp": rng.random() < 0.4,
        "allow_simplex": rng.random() < 0.7,
        "target_front_run_pts": rng.choice([0.0, 0.0, 0.25, 0.5]),
        "price_increment": rng.choice([None, None, 0.25, 0.5, 0.1]),
        "ema_runner_fraction": rng.choice([0.0, 0.0, 0.25, 0.5, 0.9]),
    }


def _case(
    strategy: dict[str, Any],
    columns: list[tuple[str, Any]],
    decision_ns: int | None,
    params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "row": {"decision_ns": decision_ns, "columns": columns},
        "params": params,
    }


def _encode_cell(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        nanoseconds = int(value.value)
        assert nanoseconds % _SECOND_NS == 0, "stamps are whole seconds"
        return nanoseconds
    if value is None:
        return None
    if isinstance(value, str):
        assert value == "invalid"
        return "invalid"
    number = float(value)
    if math.isnan(number):
        return None
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _encode_float(value: float) -> float | str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


def _encode_slot(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, int):
        return int(value)
    return _encode_float(float(value))


def _encode_params(params: dict[str, Any]) -> dict[str, Any]:
    setup = params["trade_setup"]
    return {
        "direction": params["direction"],
        "entry_price": _encode_float(params["entry_price"]),
        "min_dist": _encode_float(params["min_dist"]),
        "sl_fraction": _encode_float(params["sl_fraction"]),
        "tp_fraction": _encode_float(params["tp_fraction"]),
        "exit_mode": params["exit_mode"],
        "buffer_pts": _encode_float(params["buffer_pts"]),
        "max_tp_distance": _encode_float(params["max_tp_distance"]),
        "rr_bounds": None
        if params["rr_bounds"] is None
        else [_encode_float(v) for v in params["rr_bounds"]],
        "htf": list(params["htf"]),
        "entry_timeframe_floor": params["entry_timeframe_floor"],
        "standard_deviation_timeframes": None
        if params["standard_deviation_timeframes"] is None
        else list(params["standard_deviation_timeframes"]),
        "trade_setup": setup,
        "tp_selections": None
        if params["tp_selections"] is None
        else [_encode_slot(v) for v in params["tp_selections"]],
        "tp_z": None if params["tp_z"] is None else [_encode_float(v) for v in params["tp_z"]],
        "allow_multi_tp": params["allow_multi_tp"],
        "allow_simplex": params["allow_simplex"],
        "target_front_run_pts": _encode_float(params["target_front_run_pts"]),
        "price_increment": None
        if params["price_increment"] is None
        else _encode_float(params["price_increment"]),
        "ema_runner_fraction": _encode_float(params["ema_runner_fraction"]),
    }


class _SnapshotStrategy:
    """Stands in for a strategy: exposes only the attributes ``place_strategy_order`` reads."""

    def __init__(self, snapshot: dict[str, Any]) -> None:
        candidates = [(name, level) for name, level in snapshot["sl_candidates"]]
        self.sl_candidates = lambda *, direction, row: list(candidates)
        if snapshot["sl_reference_defined"]:
            value = snapshot["sl_reference"]
            self.sl_reference = lambda *, direction, row: value
        if snapshot["manipulation_filter"] is not None:
            self.manipulation_filter = snapshot["manipulation_filter"]


def _series(columns: list[tuple[str, Any]], decision_ns: int | None) -> pd.Series:
    return pd.Series(
        [value for _, value in columns],
        index=[name for name, _ in columns],
        dtype=object,
        name=None if decision_ns is None else pd.Timestamp(decision_ns),
    )


def _encode_reference(reference: Any) -> dict[str, Any]:
    confirmed = (
        None if reference.confirmed_at is None else int(pd.Timestamp(reference.confirmed_at).value)
    )
    return {
        "name": reference.name,
        "timeframe": reference.timeframe,
        "original_price": reference.original_price,
        "adjusted_price": reference.adjusted_price,
        "confirmed_at_ns": confirmed,
        "reason": reference.reason,
        "sources": list(reference.sources),
        "fallback_reason": reference.fallback_reason,
    }


def _encode_geometry(geometry: OrderGeometry) -> dict[str, Any]:
    return {
        "sl_price": geometry.sl_price,
        "tp_price": geometry.tp_price,
        "sl_ref": geometry.sl_ref,
        "tp_ref": geometry.tp_ref,
        "sl_buffer": geometry.sl_buffer,
        "planned_rr": geometry.planned_rr,
        "exit_mode": geometry.exit_mode,
        "manipulation": geometry.manipulation,
        "n_sl": geometry.n_sl,
        "n_tp": geometry.n_tp,
        "rejected": geometry.rejected,
        "reject_kind": geometry.reject_kind,
        "sl_index": geometry.sl_index,
        "tp_index": geometry.tp_index,
        "sl_menu": [[name, price] for name, price in geometry.sl_menu],
        "tp_menu": [[name, price] for name, price in geometry.tp_menu],
        "tp1_price": geometry.tp1_price,
        "tp2_price": geometry.tp2_price,
        "tp3_price": geometry.tp3_price,
        "tp1_ref": geometry.tp1_ref,
        "tp2_ref": geometry.tp2_ref,
        "tp3_ref": geometry.tp3_ref,
        "tp_lot_fractions": list(geometry.tp_lot_fractions),
        "tp_indices": list(geometry.tp_indices),
        "tp_references": [_encode_reference(reference) for reference in geometry.tp_references],
        "ema_runner_fraction": geometry.ema_runner_fraction,
    }


def _geometry(case: dict[str, Any]) -> OrderGeometry:
    """The reference's ``OrderGeometry`` for one case; a ``ValueError`` propagates."""
    params = case["params"]
    setup = params["trade_setup"]
    strategy = _SnapshotStrategy(case["strategy"])
    row = _series(case["row"]["columns"], case["row"]["decision_ns"])
    return place_strategy_order(
        strategy,
        direction=params["direction"],
        entry_price=params["entry_price"],
        feat_row=row,
        min_dist=params["min_dist"],
        sl_fraction=params["sl_fraction"],
        tp_fraction=params["tp_fraction"],
        exit_mode=params["exit_mode"],
        buffer_pts=params["buffer_pts"],
        max_tp_distance=params["max_tp_distance"],
        rr_bounds=None if params["rr_bounds"] is None else tuple(params["rr_bounds"]),
        htf=tuple(params["htf"]),
        entry_timeframe_floor=params["entry_timeframe_floor"],
        standard_deviation_timeframes=None
        if params["standard_deviation_timeframes"] is None
        else tuple(params["standard_deviation_timeframes"]),
        tp_selections=None if params["tp_selections"] is None else tuple(params["tp_selections"]),
        tp_z=None if params["tp_z"] is None else tuple(params["tp_z"]),
        allow_multi_tp=params["allow_multi_tp"],
        allow_simplex=params["allow_simplex"],
        target_front_run_pts=params["target_front_run_pts"],
        price_increment=params["price_increment"],
        ema_runner_fraction=params["ema_runner_fraction"],
        trade_setup=None
        if setup is None
        else SimpleNamespace(idea=setup["idea"], setup_timeframe=setup["setup_timeframe"]),
    )


def _run(case: dict[str, Any]) -> dict[str, Any]:
    """The reference's output for one case, or the ValueError it raises."""
    try:
        geometry = _geometry(case)
    except ValueError:
        return {"refused": "ValueError"}
    return {"geometry": _encode_geometry(geometry)}


def _encode_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "strategy": case["strategy"],
        "row": {
            "decision_ns": case["row"]["decision_ns"],
            "columns": [[name, _encode_cell(value)] for name, value in case["row"]["columns"]],
        },
        "params": _encode_params(case["params"]),
        "expected": _run(case),
    }


def _params_with(overrides: dict[str, Any]) -> dict[str, Any]:
    base = {
        "direction": 1,
        "entry_price": ENTRY,
        "min_dist": 0.0,
        "sl_fraction": 1.0,
        "tp_fraction": 0.5,
        "exit_mode": "structural",
        "buffer_pts": 0.0,
        "max_tp_distance": 20.0,
        "rr_bounds": None,
        "htf": ("M5", "M15", "H1"),
        "entry_timeframe_floor": "M1",
        "standard_deviation_timeframes": None,
        "trade_setup": None,
        "tp_selections": None,
        "tp_z": None,
        "allow_multi_tp": False,
        "allow_simplex": True,
        "target_front_run_pts": 0.0,
        "price_increment": None,
        "ema_runner_fraction": 0.0,
    }
    base.update(overrides)
    return base


def _handcrafted() -> list[dict[str, Any]]:
    """Fixed boundary cases: an empty menu, every reject path and every refusal."""
    stop_strategy = {
        "sl_candidates": [["strat_a", ENTRY - 2.0]],
        "sl_reference_defined": False,
        "sl_reference": None,
        "manipulation_filter": None,
    }
    target_columns = [("last_swing_high", ENTRY + 3.0), ("asian_high", ENTRY + 6.0)]
    no_strategy = {
        "sl_candidates": [],
        "sl_reference_defined": False,
        "sl_reference": None,
        "manipulation_filter": None,
    }
    decision = BASE_DECISION_NS
    cases = [
        _case(no_strategy, [], decision, _params_with({})),
        _case(
            stop_strategy,
            target_columns,
            decision,
            _params_with({"exit_mode": "ema_21", "ema_runner_fraction": 0.5}),
        ),
        _case(
            stop_strategy,
            [*target_columns, ("ema_21", ENTRY)],
            decision,
            _params_with(
                {
                    "exit_mode": "ema_21",
                    "ema_runner_fraction": 0.5,
                    "allow_multi_tp": True,
                    "tp_selections": (0, 1, None),
                }
            ),
        ),
        _case(stop_strategy, target_columns, decision, _params_with({"exit_mode": "ema_21"})),
        _case(
            stop_strategy,
            [*target_columns, ("ema_21", ENTRY)],
            decision,
            _params_with({"exit_mode": "ema_21"}),
        ),
        _case(
            stop_strategy,
            [],
            decision,
            _params_with({"exit_mode": "ema_21", "ema_runner_fraction": 0.5}),
        ),
        _case(stop_strategy, target_columns, decision, _params_with({"rr_bounds": (5.0, 6.0)})),
        _case(stop_strategy, [], decision, _params_with({})),
        _case(
            stop_strategy,
            target_columns,
            decision,
            _params_with(
                {"tp_selections": (0.2, 0.8, 1.0), "tp_z": (0.5, -0.5), "allow_multi_tp": True}
            ),
        ),
        # Refusals: each reaches a ValueError in the reference.
        _case(stop_strategy, target_columns, decision, _params_with({"direction": 0})),
        _case(
            stop_strategy,
            target_columns,
            decision,
            _params_with({"exit_mode": "ema_21", "ema_runner_fraction": 1.0}),
        ),
        _case(stop_strategy, target_columns, decision, _params_with({"ema_runner_fraction": -0.1})),
        _case(
            stop_strategy, target_columns, decision, _params_with({"target_front_run_pts": -0.5})
        ),
        _case(stop_strategy, target_columns, decision, _params_with({"htf": ("M7",)})),
        _case(stop_strategy, target_columns, decision, _params_with({"price_increment": 0.0})),
        _case(stop_strategy, target_columns, decision, _params_with({"tp_fraction": float("nan")})),
        _case(
            stop_strategy, target_columns, decision, _params_with({"entry_timeframe_floor": "M2"})
        ),
    ]
    return cases


def _random_cases() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    for _ in range(RANDOM_CASES):
        decision_ns = BASE_DECISION_NS + rng.randrange(0, 10**12)
        cases.append(
            _case(
                _strategy(rng),
                _columns(rng, decision_ns),
                decision_ns if rng.random() < 0.95 else None,
                _params(rng),
            )
        )
    return cases


def _document() -> dict[str, Any]:
    cases = [_encode_case(case) for case in [*_handcrafted(), *_random_cases()]]
    return {
        "schema_version": "native_protective_menus.v1",
        "semantics_version": "native-decisioning.protective-menus.v1",
        "generator": "tests/integration/parity/test_native_protective_menus_fixture.py",
        "seed": SEED,
        "constants": {
            "timeframe_order": list(TIMEFRAME_ORDER),
            "standard_deviation_levels": [
                [level, f"standard_deviation_level_{level_token(level)}_price"]
                for level in SWING_LEVELS
            ],
        },
        "cases": cases,
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_every_reject_path_and_both_outcomes() -> None:
    cases = _document()["cases"]
    results = [case["expected"] for case in cases]
    refused = [result for result in results if "refused" in result]
    geometries = [result["geometry"] for result in results if "geometry" in result]
    assert len(refused) >= 8
    assert {geometry["reject_kind"] for geometry in geometries if geometry["rejected"]} >= {
        "sl",
        "tp",
        "ema",
        "ema_runner_target",
    }
    assert any(
        geometry["exit_mode"] == "ema_21" and not geometry["rejected"] for geometry in geometries
    )
    assert any(
        geometry["tp_lot_fractions"] and len(geometry["tp_lot_fractions"]) > 1
        for geometry in geometries
    )
    reasons = {
        reference["reason"] for geometry in geometries for reference in geometry["tp_references"]
    }
    assert {"selected", "eligible"} <= reasons
    assert any(
        geometry["tp_references"] and geometry["tp_references"][0]["fallback_reason"]
        for geometry in geometries
    )
