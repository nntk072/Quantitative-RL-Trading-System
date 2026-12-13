"""Generator of the distribution strategy evidence fixture (NATIVE-ENVIRONMENT, strategy predicates).

Seeded rows with the exact distribution columns (absent, zero, finite and NaN values) and the baseline's
flags, idea counts and entry-idea columns. The caller-side values are resolved the way the reference reads
them (``float(row.get(col, default) or default)``, so a zero IFVG age becomes -1.0), and the expected evidence
is the real ``build_entry_evidence`` for ``DistributionStrategy`` in each entry mode, with no candidate, a long
candidate and a short candidate. NaN is stored as the string ``"nan"``. Regenerate with
``QRL_REGENERATE_DISTRIBUTION_EVIDENCE_FIXTURE=1``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd

from features.context.entry_ideas import ENTRY_IDEA_NAMES
from simulation.entry_evidence import build_entry_evidence
from simulation.entry_state import EntryCandidate
from tests.integration.parity.po3_evidence_fixture import _inputs
from trading.strategies.distribution import DistributionStrategy

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "distribution_evidence_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_DISTRIBUTION_EVIDENCE_FIXTURE"
SEED = 20261207
ROW_COUNT = 600
MODES = ("legacy", "confirmed_first_eligible", "confirmed_retest")
DEFAULTS = {"ifvg_bull_age": -1.0, "ifvg_bear_age": -1.0}
FIELDS = (
    "po3_distribution",
    "po3_distribution_direction",
    "htf_day_bias",
    "po3_distribution_after_ifvg",
    "po3_ifvg_confirmed",
    "ifvg_bull_confirmed",
    "ifvg_bear_confirmed",
    "ifvg_retest_bull",
    "ifvg_retest_bear",
    "ifvg_bull_age",
    "ifvg_bear_age",
)
STEMS = (
    "ob_bull_retest",
    "ob_bear_retest",
    "sweep_low",
    "sweep_high",
    "swing_low_event",
    "swing_high_event",
    "entry_idea_long_count",
    "entry_idea_short_count",
    "fvg_retest_bull",
    "fvg_retest_bear",
)
VALUES = (0.0, 1.0, -1.0, 2.0, 0.5, math.nan)


def _random_row(rng: random.Random) -> pd.Series:
    values: dict[str, float] = {}
    for field in FIELDS:
        if rng.random() < 0.8:
            values[field] = rng.choice(VALUES)
    for stem in STEMS:
        if rng.random() < 0.4:
            prefix = rng.choice(("", "M5_"))
            values[f"{prefix}{stem}"] = rng.choice((0.0, 1.0, 2.0))
    for name in ENTRY_IDEA_NAMES:
        for side in ("long", "short"):
            if rng.random() < 0.06:
                values[f"entry_idea_{name}_{side}"] = 1.0
    return pd.Series(values, dtype=float)


def _resolved(row: pd.Series, field: str) -> float:
    """``float(row.get(field, default) or default)``: a zero or missing value takes the default."""
    default = DEFAULTS.get(field, 0.0)
    raw = row.get(field, default)
    value = float(raw or default) if raw is not None else default
    return value


def _encode(value: float) -> float | str:
    return "nan" if math.isnan(value) else float(value)


def _candidate(direction: int | None) -> EntryCandidate | None:
    if direction is None:
        return None
    return EntryCandidate(
        direction=direction,
        setup_types=("distribution_fixture",),
        origin_bar=0,
        setup_levels_snapshot=(),
    )


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    rows = [_random_row(rng) for _ in range(ROW_COUNT)]
    cases: list[dict[str, Any]] = []
    for mode in MODES:
        strategy = DistributionStrategy(entry_mode=mode)
        for row in rows:
            fields = {field: _encode(_resolved(row, field)) for field in FIELDS}
            inputs = _inputs(row)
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
                        "mode": mode,
                        "row": fields,
                        "inputs": inputs,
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
    return {"schema": "distribution_evidence_v1", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
