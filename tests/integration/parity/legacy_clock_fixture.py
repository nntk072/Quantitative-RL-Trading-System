"""Generator of the legacy source-clock fixture (D-8, the real ``session_reference_index``).

The two legacy clock models read the wall-clock label of each bar as local time and convert it to an
instant: ``europe_helsinki`` localises the label to Europe/Helsinki; ``ftmo_mt5_us_dst`` subtracts seven
hours and localises to America/New_York. Labels in a daylight gap or overlap fail closed (refused). The
fixture covers random labels in 2024 to 2027 and every label near each European and US switch.
Regenerate with ``QRL_REGENERATE_LEGACY_CLOCK_F64_FIXTURE=1``.

Label epochs are derived in Europe/Helsinki, the zone the committed fixture was generated in, and never
in the host zone. Deriving them from naive ``datetime.timestamp()`` made the label set depend on the
machine's ``TZ`` (CI runs in UTC), so the fresh run disagreed with the committed fixture.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from market_data.transforms.sessions import session_reference_index

LABEL_ZONE = ZoneInfo("Europe/Helsinki")

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "legacy_clock_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_LEGACY_CLOCK_F64_FIXTURE=1"
MODELS = ("europe_helsinki", "ftmo_mt5_us_dst")
RANDOM = 1200


def _epoch(wall: datetime) -> int:
    return int(wall.replace(tzinfo=LABEL_ZONE).timestamp())


def _labels(rng: random.Random) -> list[int]:
    labels = [_epoch(datetime(2024, 1, 1)) + rng.randint(0, 4 * 365 * 86400) for _ in range(RANDOM)]
    for year in range(2024, 2028):
        for month in (3, 10, 11):
            for day in range(1, 32):
                try:
                    current = datetime(year, month, day)
                except ValueError:
                    break
                if current.weekday() != 6:
                    continue
                # Every hour and half hour of each Sunday in March, October and November covers the
                # European and US switches, including the gap and overlap labels after the model shifts.
                for hour in range(24):
                    for minute in (0, 30):
                        labels.append(_epoch(current + timedelta(hours=hour, minutes=minute)))
    return sorted(set(labels))


def _label_instant(model: str, wall_seconds: int) -> dict[str, Any]:
    wall = pd.DatetimeIndex([pd.Timestamp(wall_seconds, unit="s", tz="UTC")])
    try:
        instant = session_reference_index(wall, model)
        return {"refused": False, "instant_ns": int(instant[0].value)}
    except Exception:
        return {"refused": True}


def build_document() -> dict[str, Any]:
    rng = random.Random(20261222)
    labels = _labels(rng)
    cases = []
    for model in MODELS:
        for wall in labels:
            cases.append(
                {"model": model, "wall_seconds": wall, "expected": _label_instant(model, wall)}
            )
    return {
        "version": 1,
        "source": "market_data.transforms.sessions.session_reference_index (legacy clock models)",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
