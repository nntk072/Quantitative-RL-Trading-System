"""Generator of the baseline evidence fixture (NATIVE-ENVIRONMENT, strategy predicates).

Two sets of cases, each run through the real ``build_entry_evidence`` for the baseline strategy:

* every combination of the eight baseline feature flags, with no entry-idea columns, against no live
  candidate, a long candidate and a short candidate (768 cases);
* a seeded sample of rows that carry entry-idea columns, so the per-side idea context is active on some sides.

The caller's per-side idea result (``ideas_active_long/short``) is Python's ``entry_idea_context`` on the same
row. The native port consumes that result; the idea context itself stays on the caller side.

Regenerate with ``QRL_REGENERATE_BASELINE_EVIDENCE_FIXTURE=1``.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from features.context.entry_ideas import ENTRY_IDEA_NAMES, entry_idea_context
from simulation.entry_evidence import build_entry_evidence
from simulation.entry_state import EntryCandidate
from trading.strategies.baseline import BaselineStrategy

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "baseline_evidence_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BASELINE_EVIDENCE_FIXTURE"
IDEA_SAMPLE_SEED = 20261204
IDEA_SAMPLE_COUNT = 600

FLAG_NAMES = (
    "bull_retest",
    "bear_retest",
    "sweep_low",
    "sweep_high",
    "swing_low_event",
    "swing_high_event",
    "idea_long",
    "idea_short",
)


def _row(flags: dict[str, bool], ideas: list[tuple[str, str]]) -> pd.Series:
    values: dict[str, float] = {
        "ifvg_retest_bull": 1.0 if flags["bull_retest"] else 0.0,
        "fvg_retest_bull": 0.0,
        "ifvg_retest_bear": 1.0 if flags["bear_retest"] else 0.0,
        "fvg_retest_bear": 0.0,
        "sweep_low": 1.0 if flags["sweep_low"] else 0.0,
        "sweep_high": 1.0 if flags["sweep_high"] else 0.0,
        "swing_low_event": 1.0 if flags["swing_low_event"] else 0.0,
        "swing_high_event": 1.0 if flags["swing_high_event"] else 0.0,
        "entry_idea_long_count": 2.0 if flags["idea_long"] else 0.0,
        "entry_idea_short_count": 2.0 if flags["idea_short"] else 0.0,
    }
    for name, side in ideas:
        values[f"entry_idea_{name}_{side}"] = 1.0
    return pd.Series(values)


def _candidate(direction: int | None) -> EntryCandidate | None:
    if direction is None:
        return None
    return EntryCandidate(
        direction=direction,
        setup_types=("baseline_fixture",),
        origin_bar=0,
        setup_levels_snapshot=(),
    )


def _case(
    strategy: BaselineStrategy,
    flags: dict[str, bool],
    ideas: list[tuple[str, str]],
    direction: int | None,
) -> dict[str, Any]:
    row = _row(flags, ideas)
    evidence = build_entry_evidence(
        strategy=strategy,
        feature_row=row,
        bar=0,
        candidate=_candidate(direction),
        bars_index=None,
        state_machine_enabled=True,
    )
    inputs: dict[str, Any] = {name: bool(flags[name]) for name in FLAG_NAMES}
    inputs["ideas_active_long"] = bool(entry_idea_context(row, 1)["ideas"])
    inputs["ideas_active_short"] = bool(entry_idea_context(row, -1)["ideas"])
    return {
        "inputs": inputs,
        "row": {str(name): float(value) for name, value in row.items()},
        "candidate": direction,
        "expected": {
            "evidence_detected": bool(evidence.evidence_detected),
            "invalidated": bool(evidence.invalidated),
            "arm_condition": bool(evidence.arm_condition),
            "retest_confirmed": bool(evidence.retest_confirmed),
            "direction": int(evidence.direction),
        },
    }


def build_document() -> dict[str, Any]:
    strategy = BaselineStrategy()
    cases: list[dict[str, Any]] = []
    for values in itertools.product((False, True), repeat=len(FLAG_NAMES)):
        flags = dict(zip(FLAG_NAMES, values, strict=True))
        for direction in (None, 1, -1):
            cases.append(_case(strategy, flags, [], direction))
    rng = random.Random(IDEA_SAMPLE_SEED)
    names = list(ENTRY_IDEA_NAMES)
    for _ in range(IDEA_SAMPLE_COUNT):
        flags = {name: rng.random() < 0.4 for name in FLAG_NAMES}
        ideas = [
            (rng.choice(names), rng.choice(("long", "short"))) for _ in range(rng.randint(1, 3))
        ]
        direction = rng.choice((None, 1, -1))
        cases.append(_case(strategy, flags, ideas, direction))
    return {"schema": "baseline_evidence_v3", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
