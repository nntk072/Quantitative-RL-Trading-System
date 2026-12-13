"""The recorded New York DST table matches the IANA tzdata it was generated from.

NATIVE-DECISIONING item 5: the session clock takes a recorded time-zone table in place of the
pandas tz database. This pins the committed table to the tzdata and to the US DST rule.
"""

from __future__ import annotations

import datetime as dt
import json
import zoneinfo
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO / "tests" / "fixtures" / "parity" / "native" / "decisioning" / "ny_tz_transitions_v1.json"
)
ZONE = zoneinfo.ZoneInfo("America/New_York")


def _regenerate() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for year in range(2024, 2028):
        previous = None
        t = dt.datetime(year, 1, 1, tzinfo=dt.UTC)
        while t.year == year:
            offset = t.astimezone(ZONE).utcoffset()
            if previous is not None and offset != previous:
                local = t.astimezone(ZONE)
                out.append(
                    {
                        "utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "offset_seconds": int(offset.total_seconds()),  # type: ignore[union-attr]
                        "local_after": local.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
            previous = offset
            t += dt.timedelta(hours=1)
    return out


def test_committed_table_equals_the_tzdata_it_was_generated_from() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert document["transitions"] == _regenerate()


def test_transitions_follow_the_us_dst_rule_for_2026() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    by_utc = {row["utc"]: row["offset_seconds"] for row in document["transitions"]}
    assert by_utc["2026-03-08T07:00:00Z"] == -4 * 3600  # second Sunday of March: EDT starts
    assert by_utc["2026-11-01T06:00:00Z"] == -5 * 3600  # first Sunday of November: EST starts
