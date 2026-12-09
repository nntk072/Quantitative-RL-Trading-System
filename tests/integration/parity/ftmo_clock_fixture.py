"""Generator of the FTMO trading-day fixture (D-8, the real ``trading.risk.ftmo_clock.ftmo_trading_day``).

Random UTC instants across 2000 to 2100, plus the instants either side of each European daylight
switch, mapped to their Prague calendar date by the real function. Regenerate with
``QRL_REGENERATE_FTMO_CLOCK_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trading.risk.ftmo_clock import ftmo_trading_day

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "ftmo_clock_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_FTMO_CLOCK_F64_FIXTURE"
RANDOM_CASES = 3000


def _last_sunday(year: int, month: int) -> datetime:
    """01:00 UTC on the last Sunday of ``month``: the European daylight switch instant."""
    last = datetime(year, month, 31, tzinfo=UTC)
    while last.weekday() != 6:
        last -= timedelta(days=1)
    return last.replace(hour=1)


def _instants(rng: random.Random) -> list[int]:
    values: list[int] = []
    for _ in range(RANDOM_CASES):
        values.append(rng.randint(946_684_800, 4_102_444_800))  # 2000-01-01 .. 2100-01-01
    for year in range(2000, 2101):
        for month in (3, 10):
            switch = int(_last_sunday(year, month).timestamp())
            values.extend([switch - 1, switch, switch + 1, switch + 3599, switch + 3600])
    return sorted(set(values))


def build_document() -> dict[str, Any]:
    rng = random.Random(20261215)
    cases = []
    for seconds in _instants(rng):
        instant = datetime.fromtimestamp(seconds, tz=UTC)
        cases.append({"utc_seconds": seconds, "prague_date": ftmo_trading_day(instant).isoformat()})
    return {
        "version": 1,
        "source": "trading.risk.ftmo_clock.ftmo_trading_day (zoneinfo Europe/Prague)",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
