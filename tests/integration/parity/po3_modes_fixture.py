"""Generator of the PO3/IFVG non-legacy context direction fixture (NATIVE-ENVIRONMENT, strategy predicates).

Seeded rows for the confirmed-first, confirmed-retest and pre-confirmation modes. The caller-side flags are the
reference's own matchers (``_any``, ``_flag``, the signed distribution value, and the reference
``_candidate_age_ok`` per side). The expected direction is the real ``context_direction`` of
``PO3IFVGStrategy`` in that mode. Regenerate with ``QRL_REGENERATE_PO3_MODES_FIXTURE=1``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd

from trading.strategies.po3_ifvg import PO3IFVGStrategy, _any, _flag

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "po3_modes_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_PO3_MODES_FIXTURE"
SEED = 20261209
ROW_COUNT = 5000
MODES = ("confirmed_first_eligible", "confirmed_retest", "preconfirmation_exploratory")
PREFIXES = ("", "M5_")
FLAG_STEMS = (
    "po3_ifvg_confirmed",
    "po3_distribution_after_ifvg",
    "ifvg_retest_bull",
    "ifvg_retest_bear",
    "fvg_retest_bull",
    "fvg_retest_bear",
)
AGE_STEMS = ("ifvg_bull_age", "ifvg_bear_age")


def _random_row(rng: random.Random) -> pd.Series:
    values: dict[str, float] = {}
    for stem in FLAG_STEMS:
        if rng.random() < 0.9:
            values[f"{rng.choice(PREFIXES)}{stem}"] = (
                rng.choice((0.0, 0.0, 0.0, 1.0, math.nan))
                if stem == "po3_ifvg_confirmed"
                else rng.choice((1.0, 1.0, 1.0, 0.0, math.nan))
            )
    if rng.random() < 0.95:
        values["po3_distribution_direction"] = rng.choice((-1.0, 1.0, 1.0, -1.0, 0.0, math.nan))
    for stem in AGE_STEMS:
        if rng.random() < 0.85:
            values[f"{rng.choice(PREFIXES)}{stem}"] = rng.choice(
                (1.0, 2.0, 3.0, 4.0, 7.0, 0.0, math.nan)
            )
    return pd.Series(values, dtype=float)


def _flags(row: pd.Series, strategy: PO3IFVGStrategy) -> dict[str, Any]:
    distribution = row.get("po3_distribution_direction", 0.0)
    try:
        dist_value = float(distribution) if distribution is not None else 0.0
    except (TypeError, ValueError):
        dist_value = 0.0
    return {
        "ifvg_confirmed": bool(_flag(row, "po3_ifvg_confirmed")),
        "distribution_direction": "nan" if math.isnan(dist_value) else dist_value,
        "after_ifvg": bool(_flag(row, "po3_distribution_after_ifvg")),
        "ifvg_retest_bull": bool(_any(row, "ifvg_retest_bull")),
        "ifvg_retest_bear": bool(_any(row, "ifvg_retest_bear")),
        "age_ok_bull": bool(strategy._candidate_age_ok(row, "bull")),
        "age_ok_bear": bool(strategy._candidate_age_ok(row, "bear")),
        "fvg_retest_bull": bool(_any(row, "fvg_retest_bull")),
        "fvg_retest_bear": bool(_any(row, "fvg_retest_bear")),
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    rows = [_random_row(rng) for _ in range(ROW_COUNT)]
    cases: list[dict[str, Any]] = []
    for mode in MODES:
        strategy = PO3IFVGStrategy(entry_mode=mode, candidate_max_age_bars=5)
        for row in rows:
            cases.append(
                {
                    "mode": mode,
                    "inputs": _flags(row, strategy),
                    "expected_direction": int(strategy.context_direction(row)),
                }
            )
    return {"schema": "po3_modes_v1", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
