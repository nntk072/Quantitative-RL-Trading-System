"""Generator of the PO3/IFVG evidence fixture (NATIVE-ENVIRONMENT, strategy predicates).

Seeded rows carrying the PO3 flag stems, the baseline's sweep, swing and retest stems, the entry-idea counts and
idea columns. For each row the caller-side inputs are derived with the reference matchers (the PO3 flags, the
retest, sweep and swing flags, the idea counts, and Python's per-side ``entry_idea_context``), and the expected
evidence is the real ``build_entry_evidence`` for ``PO3IFVGStrategy`` (legacy mode) with a candidate of no
side, long or short. Regenerate with ``QRL_REGENERATE_PO3_EVIDENCE_FIXTURE=1``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.context.entry_ideas import ENTRY_IDEA_NAMES, entry_idea_context
from simulation.entry_evidence import build_entry_evidence
from simulation.entry_state import EntryCandidate
from tests.integration.parity.po3_direction_fixture import (
    FLAG_STEMS as PO3_STEMS,
)
from tests.integration.parity.po3_direction_fixture import SIGNED_STEM
from tests.integration.parity.po3_direction_fixture import _flags as po3_flags
from trading.strategies.po3_ifvg import PO3IFVGStrategy, _any

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "po3_evidence_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_PO3_EVIDENCE_FIXTURE"
SEED = 20261206
ROW_COUNT = 1500
EXTRA_STEMS = (
    "sweep_low",
    "sweep_high",
    "swing_low_event",
    "swing_high_event",
    "entry_idea_long_count",
    "entry_idea_short_count",
)
PREFIXES = ("", "M5_", "H1_")


def _random_row(rng: random.Random) -> pd.Series:
    values: dict[str, float] = {}
    for stem in PO3_STEMS:
        if rng.random() < 0.6:
            values[f"{rng.choice(PREFIXES)}{stem}"] = rng.choice((0.0, 1.0, 1.0, math.nan))
    if rng.random() < 0.6:
        values[f"{rng.choice(PREFIXES)}{SIGNED_STEM}"] = rng.choice((-1.0, 1.0, 0.0, math.nan))
    for stem in EXTRA_STEMS:
        if rng.random() < 0.35:
            values[stem] = rng.choice((0.0, 1.0, 2.0))
    for name in ENTRY_IDEA_NAMES:
        for side in ("long", "short"):
            if rng.random() < 0.08:
                values[f"entry_idea_{name}_{side}"] = 1.0
    return pd.Series(values, dtype=float)


def _candidate(direction: int | None) -> EntryCandidate | None:
    if direction is None:
        return None
    return EntryCandidate(
        direction=direction,
        setup_types=("po3_fixture",),
        origin_bar=0,
        setup_levels_snapshot=(),
    )


def _inputs(row: pd.Series) -> dict[str, bool]:
    def flagged(stem: str) -> bool:
        return bool(_any(row, stem))

    bull = flagged("ifvg_retest_bull") or flagged("fvg_retest_bull")
    bear = flagged("ifvg_retest_bear") or flagged("fvg_retest_bear")

    def count_positive(column: str) -> bool:
        try:
            value = float(row.get(column, 0.0) or 0.0)
        except (TypeError, ValueError):
            return False
        return bool(np.isfinite(value) and value > 0.0)

    return {
        "bull_retest": bull,
        "bear_retest": bear,
        "sweep_low": flagged("sweep_low"),
        "sweep_high": flagged("sweep_high"),
        "swing_low_event": flagged("swing_low_event"),
        "swing_high_event": flagged("swing_high_event"),
        "idea_long": count_positive("entry_idea_long_count"),
        "idea_short": count_positive("entry_idea_short_count"),
        "ideas_active_long": bool(entry_idea_context(row, 1)["ideas"]),
        "ideas_active_short": bool(entry_idea_context(row, -1)["ideas"]),
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    rows = [_random_row(rng) for _ in range(ROW_COUNT)]
    cases: list[dict[str, Any]] = []
    for require in (False, True):
        strategy = PO3IFVGStrategy(require_price_retest=require)
        for row in rows:
            for direction in (None, 1, -1):
                evidence = build_entry_evidence(
                    strategy=strategy,
                    feature_row=row,
                    bar=0,
                    candidate=_candidate(direction),
                    bars_index=None,
                    state_machine_enabled=True,
                )
                cases.append(
                    {
                        "require_price_retest": require,
                        "po3_flags": po3_flags(row),
                        "inputs": _inputs(row),
                        "candidate": direction,
                        "expected": {
                            "evidence_detected": bool(evidence.evidence_detected),
                            "invalidated": bool(evidence.invalidated),
                            "arm_condition": bool(evidence.arm_condition),
                            "retest_confirmed": bool(evidence.retest_confirmed),
                            "direction": int(evidence.direction),
                        },
                    }
                )
    return {"schema": "po3_evidence_v1", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
