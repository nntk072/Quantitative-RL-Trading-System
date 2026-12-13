"""Cross-language fixture for the protective distance bounds of a candidate slot (NATIVE-DECISIONING item 5).

This covers ``simulation.environment.candidate_geometry_observation._geometry_distances`` with its
``_distance_bounds`` reduction and the minimum stop distance ``TradingEnv._min_sl_distance`` (the bounds the
observation builder takes for each candidate at its market and limit entry prices). The committed
``tests/fixtures/parity/native/decisioning/candidate_distance_v1.json`` records, for each case, the feature row (the
protective-menu columns of ``test_native_protective_menus_fixture`` plus the decision ATR), the strategy
snapshot (the strategy's three reads), the environment constants the reference reads (the minimum stop
points and ATR multiple, the buffer, the reward-risk range, the target timeframes, the point size) and the
reachable take-profit distance at the step, the candidate, and the entry price, together with the bounds the
reference returns, or ``refused`` when ``place_strategy_order`` raises ValueError.

The env is a stub that exposes exactly the attributes the reference reads: the strategy is the protective
generator's snapshot stand-in, ``_min_sl_distance`` is the reference method bound to the stub, and
``_max_tp_here`` returns the recorded value. Rows are scalar-only; the decision time is the row's index name,
as the reference reads it.

Encoding: a float is a JSON number, except that NaN is ``"nan"`` and infinities are ``"inf"`` and ``"-inf"``;
``null`` is ``None``. The row cells use the protective fixture's encoding.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_CANDIDATE_DISTANCE=1`` to rewrite the file after an intentional change
to the Python reference.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from decisioning.trade_setup import TRADE_SETUP_CANDIDATES, TRADE_SETUP_CATEGORY_COUNT
from simulation.environment import candidate_geometry_observation as geometry
from simulation.environment.env import TradingEnv
from tests.integration.parity.test_native_protective_menus_fixture import (
    BASE_DECISION_NS,
    _encode_cell,
    _encode_float,
    _SnapshotStrategy,
    _strategy,
)
from tests.integration.parity.test_native_protective_menus_fixture import (
    _columns as protective_columns,
)
from tests.integration.parity.test_native_protective_menus_fixture import (
    _series as protective_series,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "candidate_distance_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_CANDIDATE_DISTANCE"
SEED = 0x5152_4C44_000C_0001
RANDOM_CASES = 240


def _encode_strategy(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "sl_candidates": [
            [name, _encode_float(price)] for name, price in snapshot["sl_candidates"]
        ],
        "sl_reference_defined": bool(snapshot["sl_reference_defined"]),
        "sl_reference": None
        if snapshot["sl_reference"] is None
        else _encode_float(snapshot["sl_reference"]),
        "manipulation_filter": snapshot["manipulation_filter"],
    }


STANDARD_DEVIATION_IDS = tuple(
    candidate_id
    for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT)
    if TRADE_SETUP_CANDIDATES[candidate_id].idea == "standard_deviation"
)


def _case(rng: random.Random) -> dict[str, Any]:
    decision_ns = BASE_DECISION_NS + rng.randrange(0, 10**12)
    columns = list(protective_columns(rng, decision_ns))
    if rng.random() < 0.3:
        candidate_id = rng.choice(STANDARD_DEVIATION_IDS)
    else:
        candidate_id = rng.randint(1, TRADE_SETUP_CATEGORY_COUNT - 1)
    candidate = TRADE_SETUP_CANDIDATES[candidate_id]
    entry = rng.choice([100.0, 100.0 + rng.uniform(-3.0, 3.0), 100.0 + rng.uniform(-30.0, 30.0)])
    if candidate.idea == "standard_deviation" and rng.random() < 0.8:
        # The level-1 stop of a standard-deviation candidate, on the stop side of the entry.
        timeframe = str(candidate.setup_timeframe).upper()
        name = (
            "standard_deviation_level_1_price"
            if timeframe == "M1"
            else f"{timeframe}_standard_deviation_level_1_price"
        )
        offset = rng.uniform(0.5, 4.0)
        value = entry - offset if int(candidate.direction) == 1 else entry + offset
        columns = [
            (column, value) if column == name else (column, cell) for column, cell in columns
        ]
        if name not in {column for column, _ in columns}:
            columns.append((name, value))
    roll = rng.random()
    atr_5: float | None
    if roll < 0.7:
        atr_5 = rng.uniform(0.5, 5.0)
    elif roll < 0.8:
        atr_5 = float("nan")
    else:
        atr_5 = None
    if atr_5 is not None:
        columns.append(("atr_5", atr_5))
    if atr_5 is None or rng.random() < 0.3:
        columns.append(("atr", rng.uniform(0.5, 5.0) if rng.random() < 0.7 else 0.0))
    atr = atr_5 if atr_5 is not None and math.isfinite(atr_5) and atr_5 > 0 else 1.0

    snapshot = _strategy(rng)
    env_constants: dict[str, Any] = {
        "min_sl_points": rng.choice([0.0, 0.25, 1.0, 2.0]),
        "min_sl_atr_mult": rng.choice([0.0, 0.5, 1.0, 2.0]),
        "sl_buffer_pts": rng.choice([0.0, 0.25, 0.5]),
        "rr_ratio_range": rng.choice([(1.0, 3.0), (1.5, 5.0), (0.5, 2.0), (1.0, 1.0)]),
        "target_timeframes": rng.choice(
            [("M5", "M15", "H1"), ("M5", "H1"), ("M1", "M5", "M15", "H1", "D1")]
        ),
        "point_size": rng.choice([0.01, 0.1, 0.25]),
        "max_tp_distance": rng.choice([4.0, 8.0, 15.0, float("inf"), float("nan")]),
    }
    env = SimpleNamespace(
        strategy=_SnapshotStrategy(snapshot),
        min_sl_points=env_constants["min_sl_points"],
        min_sl_atr_mult=env_constants["min_sl_atr_mult"],
        sl_buffer_pts=env_constants["sl_buffer_pts"],
        rr_ratio_range=env_constants["rr_ratio_range"],
        _target_timeframes=env_constants["target_timeframes"],
        cost_model=SimpleNamespace(point_size=env_constants["point_size"]),
        _max_tp_here=lambda: env_constants["max_tp_distance"],
    )
    env._min_sl_distance = lambda feat_row: TradingEnv._min_sl_distance(cast(Any, env), feat_row)
    row = protective_series(columns, decision_ns)
    bounds: Any
    try:
        bounds = geometry._geometry_distances(env, row, candidate, entry, atr)
    except ValueError:
        bounds = "refused"
    if bounds == "refused":
        expected: Any = "refused"
    elif bounds is None:
        expected = None
    else:
        expected = [_encode_float(float(value)) for value in bounds]

    return {
        "decision_ns": decision_ns,
        "columns": [[name, _encode_cell(value)] for name, value in columns],
        "strategy": _encode_strategy(snapshot),
        "env": {
            "min_sl_points": _encode_float(env_constants["min_sl_points"]),
            "min_sl_atr_mult": _encode_float(env_constants["min_sl_atr_mult"]),
            "sl_buffer_pts": _encode_float(env_constants["sl_buffer_pts"]),
            "rr_bounds": [_encode_float(value) for value in env_constants["rr_ratio_range"]],
            "htf": list(env_constants["target_timeframes"]),
            "point_size": _encode_float(env_constants["point_size"]),
            "max_tp_distance": _encode_float(env_constants["max_tp_distance"]),
        },
        "candidate_id": candidate_id,
        "idea": candidate.idea,
        "timeframe": candidate.setup_timeframe,
        "direction": int(candidate.direction),
        "entry_price": _encode_float(entry),
        "atr": _encode_float(atr),
        "expected": expected,
    }


def _document() -> dict[str, Any]:
    rng = random.Random(SEED)
    return {
        "schema_version": "native_candidate_distance.v1",
        "semantics_version": "native-decisioning.candidate-distance.v1",
        "generator": "tests/integration/parity/test_native_candidate_distance_fixture.py",
        "seed": SEED,
        "cases": [_case(rng) for _ in range(RANDOM_CASES)],
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_fixture_covers_bounds_absence_and_standard_deviation() -> None:
    # place_strategy_order raises ValueError only for inputs the observation builder never passes (a
    # timeframe outside the catalog, a direction other than +-1, an invalid increment), so no refusal is
    # recorded; the replay refuses such a case if one appears.
    cases = _document()["cases"]
    bounded = [case for case in cases if isinstance(case["expected"], list)]
    assert len(bounded) >= 40
    assert sum(1 for case in bounded if case["idea"] == "standard_deviation") >= 3
    assert any(case["expected"] is None for case in cases)
