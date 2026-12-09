"""Generator of the structural reads fixture (NATIVE-ENVIRONMENT, strategy predicates).

The PO3/IFVG and distribution ``sl_reference`` and ``target_candidates`` on seeded rows whose levels are present,
absent, finite or NaN, for both directions. Expected values come from the real strategy methods. NaN is stored as
the string ``"nan"``; a missing ``sl_reference`` is ``null``. Regenerate with
``QRL_REGENERATE_STRUCTURE_READS_FIXTURE=1``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd

from trading.strategies.distribution import DistributionStrategy
from trading.strategies.po3_ifvg import PO3IFVGStrategy

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "structure_reads_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_STRUCTURE_READS_FIXTURE"
SEED = 20261208
ROW_COUNT = 800
LEVELS = (
    "po3_manipulation_low",
    "po3_manipulation_high",
    "sweep_low_level",
    "sweep_high_level",
    "prev_day_high",
    "prev_day_low",
)
VALUES = (100.0, 99.5, 101.25, -3.0, 0.0, math.nan)


def _row(rng: random.Random) -> pd.Series:
    values: dict[str, float] = {}
    for level in LEVELS:
        if rng.random() < 0.8:
            values[level] = rng.choice(VALUES)
    return pd.Series(values, dtype=float)


def _encode(value: float | None) -> float | str | None:
    if value is None:
        return None
    return "nan" if math.isnan(value) else float(value)


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    po3 = PO3IFVGStrategy()
    distribution = DistributionStrategy()
    cases: list[dict[str, Any]] = []
    for _ in range(ROW_COUNT):
        row = _row(rng)
        levels = {level: _encode(float(row.get(level, math.nan))) for level in LEVELS}
        for direction in (1, -1):
            po3_ref = po3.sl_reference(direction=direction, row=row)
            dist_ref = distribution.sl_reference(direction=direction, row=row)
            targets_po3 = po3.target_candidates(direction=direction, row=row)
            targets_dist = distribution.target_candidates(direction=direction, row=row)
            cases.append(
                {
                    "direction": direction,
                    "levels": levels,
                    "expected": {
                        "po3_sl_reference": _encode(None if po3_ref is None else float(po3_ref)),
                        "distribution_sl_reference": _encode(
                            None if dist_ref is None else float(dist_ref)
                        ),
                        "po3_targets": {
                            key: _encode(float(value)) for key, value in targets_po3.items()
                        },
                        "distribution_targets": {
                            key: _encode(float(value)) for key, value in targets_dist.items()
                        },
                    },
                }
            )
    return {"schema": "structure_reads_v1", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
