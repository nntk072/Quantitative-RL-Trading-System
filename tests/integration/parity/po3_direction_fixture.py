"""Generator of the PO3/IFVG legacy direction fixture (NATIVE-ENVIRONMENT, strategy predicates).

Seeded random feature rows with timeframe-prefixed and bare columns. For each row the caller-side flags are
derived with the reference's own matcher (``_any`` and the signed-distribution scan), and the expected
direction is the real ``PO3IFVGStrategy._independent_idea_direction`` (the ``legacy`` entry mode). Both
price-retest settings are covered. Regenerate with ``QRL_REGENERATE_PO3_DIRECTION_FIXTURE=1``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading.column_schema import suffix_columns
from trading.strategies.po3_ifvg import PO3IFVGStrategy, _any

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "po3_direction_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_PO3_DIRECTION_FIXTURE"
SEED = 20261205
ROW_COUNT = 4000
FLAG_STEMS = (
    "po3_distribution_after_ifvg",
    "ifvg_bull_active",
    "ifvg_bear_active",
    "ob_bull_retest",
    "ob_bear_retest",
    "standard_deviation_entry_long",
    "standard_deviation_entry_short",
    "fvg_retest_bull",
    "ifvg_retest_bull",
    "fvg_retest_bear",
    "ifvg_retest_bear",
    "fvg_bull_active",
    "fvg_bear_active",
)
SIGNED_STEM = "po3_distribution_direction"
PREFIXES = ("", "M5_", "H1_")


def _random_row(rng: random.Random) -> pd.Series:
    values: dict[str, float] = {}
    for stem in FLAG_STEMS:
        if rng.random() < 0.75:
            prefix = rng.choice(PREFIXES)
            values[f"{prefix}{stem}"] = rng.choice((0.0, 1.0, 1.0, 1.0, math.nan))
    if rng.random() < 0.8:
        prefix = rng.choice(PREFIXES)
        values[f"{prefix}{SIGNED_STEM}"] = rng.choice((-1.0, 1.0, 1.0, -1.0, 0.0, math.nan))
    return pd.Series(values, dtype=float)


def _flags(row: pd.Series) -> dict[str, bool]:
    signed = []
    for column in suffix_columns(row.index, (SIGNED_STEM,)):
        try:
            signed.append(float(row.get(column, np.nan)))
        except (TypeError, ValueError):
            continue
    finite = [value for value in signed if np.isfinite(value)]
    return {
        "dist_after_ifvg": bool(_any(row, "po3_distribution_after_ifvg")),
        "dist_long": any(value > 0.0 for value in finite),
        "dist_short": any(value < 0.0 for value in finite),
        "ifvg_bull_active": bool(_any(row, "ifvg_bull_active")),
        "ifvg_bear_active": bool(_any(row, "ifvg_bear_active")),
        "ob_bull_retest": bool(_any(row, "ob_bull_retest")),
        "ob_bear_retest": bool(_any(row, "ob_bear_retest")),
        "sd_long": bool(_any(row, "standard_deviation_entry_long")),
        "sd_short": bool(_any(row, "standard_deviation_entry_short")),
        "fvg_retest_bull": bool(_any(row, "fvg_retest_bull")),
        "ifvg_retest_bull": bool(_any(row, "ifvg_retest_bull")),
        "fvg_retest_bear": bool(_any(row, "fvg_retest_bear")),
        "ifvg_retest_bear": bool(_any(row, "ifvg_retest_bear")),
        "fvg_bull_active": bool(_any(row, "fvg_bull_active")),
        "fvg_bear_active": bool(_any(row, "fvg_bear_active")),
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    rows = [_random_row(rng) for _ in range(ROW_COUNT)]
    cases: list[dict[str, Any]] = []
    for require in (False, True):
        strategy = PO3IFVGStrategy(require_price_retest=require)
        for row in rows:
            cases.append(
                {
                    "require_price_retest": require,
                    "flags": _flags(row),
                    "expected_direction": int(strategy._independent_idea_direction(row)),
                    "expected_po3_ready_long": bool(strategy._po3_ready(row, 1)),
                    "expected_po3_ready_short": bool(strategy._po3_ready(row, -1)),
                }
            )
    return {"schema": "po3_direction_v1", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
