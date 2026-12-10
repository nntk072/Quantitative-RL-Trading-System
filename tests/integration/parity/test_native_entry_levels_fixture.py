"""Cross-language fixture for the entry-level steps of ``native/decisioning`` (NATIVE-DECISIONING item 5).

The committed ``tests/fixtures/parity/native/decisioning/entry_levels_v1.json`` records the outputs of
``trading.orders.entries.select_index`` and ``trading.orders.entries.dynamic_tp`` (the trader-TP
step of ``simulation/environment/entry_runtime.py``) on a fixed set of scalar inputs: edge cases
plus a seeded random sweep. This module regenerates the file from the Python reference and
requires exact equality. The Rust crate replays the same file in
``native/decisioning/tests/entry_levels.rs``.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_LEVELS=1`` to rewrite it after an intentional change
to the Python reference. The file also pins where the native step refuses an input that the
reference answers: a NaN entry, stop or reward fraction gives a NaN target in Python.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trading.orders.entries import dynamic_tp, select_index

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "entry_levels_v1.json"
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_ENTRY_LEVELS"
SEED = 0x5152_4C44_0005_0001
SWEEP_CASES = 400


def _select_cases() -> list[dict[str, Any]]:
    edges = [0.0, 1.0, 0.5, 1 / 3, 2 / 3, 1e-300, 1.0 - 1e-16, -0.25, 1.25]
    cases: list[dict[str, Any]] = []
    for n in range(1, 8):
        for fraction in edges:
            cases.append({"fraction": fraction, "n": n})
    cases.append({"fraction": float("inf"), "n": 3})
    cases.append({"fraction": float("-inf"), "n": 3})
    rng = np.random.default_rng(SEED)
    for _ in range(SWEEP_CASES):
        cases.append({"fraction": float(rng.uniform(-0.5, 1.5)), "n": int(rng.integers(1, 12))})
    return cases


def _tp_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for direction in (1, -1, 0, 2):
        for max_tp in (None, math.inf, 0.5, 1.0, 2.0, 3.0, 4.0, 1e9):
            for reward in (0.0, 0.5, 1.0, -0.5, 2.0):
                cases.append(
                    {
                        "direction": direction,
                        "entry_price": 100.0,
                        "sl_price": 99.0,
                        "reward_fraction": reward,
                        "max_tp_distance": max_tp,
                    }
                )
    # Stop at the entry and sub-tolerance stops: no target.
    for sl in (100.0, 100.0 + 1e-13, 100.0 - 5e-13):
        cases.append(
            {
                "direction": 1,
                "entry_price": 100.0,
                "sl_price": sl,
                "reward_fraction": 0.5,
                "max_tp_distance": None,
            }
        )
    # Cap exactly at the stop distance and within the 1e-9 rejection tolerance.
    for max_tp in (1.0, 1.0 - 5e-10, 1.0 - 2e-9):
        cases.append(
            {
                "direction": -1,
                "entry_price": 100.0,
                "sl_price": 101.0,
                "reward_fraction": 0.7,
                "max_tp_distance": max_tp,
            }
        )
    rng = np.random.default_rng(SEED + 1)
    for _ in range(SWEEP_CASES):
        entry = float(rng.uniform(1.0, 50_000.0))
        gap = float(rng.uniform(-0.05, 0.05)) * entry
        cap = None if rng.random() < 0.2 else float(rng.uniform(0.0, 0.2)) * entry
        cases.append(
            {
                "direction": int(rng.choice([1, -1])),
                "entry_price": entry,
                "sl_price": entry - gap,
                "reward_fraction": float(rng.uniform(-0.2, 1.2)),
                "max_tp_distance": cap,
            }
        )
    return cases


def _expected_select(case: dict[str, Any]) -> int:
    return select_index(case["fraction"], case["n"])


def _expected_tp(case: dict[str, Any]) -> dict[str, Any]:
    target, rejected = dynamic_tp(
        direction=case["direction"],
        entry_price=case["entry_price"],
        sl_price=case["sl_price"],
        reward_fraction=case["reward_fraction"],
        max_tp_distance=case["max_tp_distance"],
    )
    return {"target": target, "rejected": rejected}


def _encode(value: float | None) -> float | str | None:
    """JSON has no infinities; they are written as strings and parsed back by the Rust test."""
    if value is None:
        return None
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _document() -> dict[str, Any]:
    select = [
        {**case, "fraction": _encode(case["fraction"]), "index": _expected_select(case)}
        for case in _select_cases()
    ]
    tp = []
    for case in _tp_cases():
        expected = _expected_tp(case)
        tp.append(
            {
                **case,
                "entry_price": _encode(case["entry_price"]),
                "sl_price": _encode(case["sl_price"]),
                "reward_fraction": _encode(case["reward_fraction"]),
                "max_tp_distance": _encode(case["max_tp_distance"]),
                "target": _encode(expected["target"]),
                "rejected": expected["rejected"],
            }
        )
    return {
        "schema_version": "native_entry_levels.v1",
        "semantics_version": "native-decisioning.entry-levels.v1",
        "generator": "tests/integration/parity/test_native_entry_levels_fixture.py",
        "seed": SEED,
        "select_index": select,
        "dynamic_tp": tp,
    }


def test_committed_fixture_equals_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_python_reference_answers_where_the_native_step_refuses() -> None:
    # Recorded divergence: the native steps refuse these inputs (fail closed). The reference does
    # not refuse dynamic_tp, it returns a NaN target; select_index raises on NaN.
    target, rejected = dynamic_tp(
        direction=1,
        entry_price=float("nan"),
        sl_price=99.0,
        reward_fraction=0.5,
        max_tp_distance=None,
    )
    assert target is not None and math.isnan(target)
    assert rejected is False
    with pytest.raises(ValueError):
        select_index(float("nan"), 3)


def test_select_index_refuses_empty_menu() -> None:
    with pytest.raises(ValueError):
        select_index(0.5, 0)
