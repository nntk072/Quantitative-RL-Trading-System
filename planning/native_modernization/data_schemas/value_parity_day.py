r"""Value-level parity for one local day: raw MT5 tick export rows vs published quote Parquet (B4).

Source rows are those whose ``<DATE>`` is the given Helsinki-local day. Each source time is converted to UTC with
``zoneinfo`` (Europe/Helsinki) independently of the pipeline. Published rows are the Parquet parts whose UTC
``event_time`` falls in that local day. The two sides are sorted by time and compared exactly on time (ms), bid, ask
and source flags (NaN equals NaN). Output: counts and mismatch counts only; no prices in the JSON.

    srun --jobid=22067819 --overlap -N1 -n1 -c4 --mem=16G \
        .venv-x86/bin/python planning/native_modernization/data_schemas/value_parity_day.py \
        --day 2025.06.02 --source data/US100.cash_202412300105_202610162349.csv \
        --parts <published tick_parts dir> --out planning/native_modernization/data_schemas/value_parity_day.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

HELSINKI = ZoneInfo("Europe/Helsinki")


def _utc_ms(day: str, hms: str) -> int:
    """UTC epoch milliseconds for a Helsinki-local ``YYYY.MM.DD`` date and ``HH:MM:SS.fff`` time."""
    y, m, d = (int(x) for x in day.split("."))
    hh, mm, rest = hms.split(":")
    ss, _, frac = rest.partition(".")
    local = dt.datetime(y, m, d, int(hh), int(mm), int(ss), tzinfo=HELSINKI, fold=0)
    ms = int(frac.ljust(3, "0")[:3]) if frac else 0
    return int(local.timestamp()) * 1000 + ms


def _source_rows(path: Path, day: str) -> list[tuple[int, float | None, float | None, int]]:
    """Raw export rows for one local day: (utc_ms, bid, ask, flags)."""
    text = subprocess.run(
        ["grep", "-a", f"^{day}\t", str(path)], capture_output=True, text=True, check=True
    ).stdout
    rows = []
    for line in text.splitlines():
        fields = line.split("\t")
        date, time, bid, ask = fields[0], fields[1], fields[2], fields[3]
        flags = int(fields[6]) if fields[6].strip() else 0
        rows.append(
            (
                _utc_ms(date, time),
                float(bid) if bid.strip() else None,
                float(ask) if ask.strip() else None,
                flags,
            )
        )
    rows.sort(key=lambda r: r[0])
    return rows


def _published_rows(parts: Path, day: str) -> list[tuple[int, float | None, float | None, int]]:
    """Published rows whose UTC instant falls in the Helsinki-local day, as (utc_ms, bid, ask, flags)."""
    import pyarrow.compute as pc  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    y, m, d = (int(x) for x in day.split("."))
    start = dt.datetime(y, m, d, tzinfo=HELSINKI)
    end = start + dt.timedelta(days=1)
    lo = int(start.timestamp()) * 1000
    hi = int(end.timestamp()) * 1000
    out = []
    for path in sorted(parts.glob("quotes_part_*.parquet")):
        table = pq.read_table(path, columns=["event_time", "bid", "ask", "source_flags"])
        ms = pc.cast(table["event_time"], "int64")
        ms = pc.divide(ms, 1_000_000)  # ns -> ms
        mask = pc.and_(pc.greater_equal(ms, lo), pc.less(ms, hi))
        sub = table.filter(mask)
        ms_col = pc.cast(sub["event_time"], "int64").to_pylist()
        bids = sub["bid"].to_pylist()
        asks = sub["ask"].to_pylist()
        flags = sub["source_flags"].to_pylist()
        for t_ns, b, a, f in zip(ms_col, bids, asks, flags, strict=True):
            out.append((t_ns // 1_000_000, b, a, int(f)))
    out.sort(key=lambda r: r[0])
    return out


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (math.isnan(a) and math.isnan(b))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--day", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = _source_rows(args.source, args.day)
    published = _published_rows(args.parts, args.day)
    count_equal = len(source) == len(published)
    time_mismatch = bid_mismatch = ask_mismatch = flag_mismatch = 0
    first_mismatch = None
    for index, (s, p) in enumerate(zip(source, published, strict=False)):
        if s[0] != p[0]:
            time_mismatch += 1
        if not _same(s[1], p[1]):
            bid_mismatch += 1
        if not _same(s[2], p[2]):
            ask_mismatch += 1
        if s[3] != p[3]:
            flag_mismatch += 1
        if first_mismatch is None and (
            s[0] != p[0] or not _same(s[1], p[1]) or not _same(s[2], p[2]) or s[3] != p[3]
        ):
            first_mismatch = index
    document = {
        "ledger": "B4 value-level parity, one local day (DATA-SCHEMAS / DATA-INGESTION)",
        "scope": "counts and mismatch counts only; no prices written",
        "day_helsinki": args.day,
        "source_rows": len(source),
        "published_rows": len(published),
        "row_counts_equal": count_equal,
        "time_mismatches": time_mismatch,
        "bid_mismatches": bid_mismatch,
        "ask_mismatches": ask_mismatch,
        "flag_mismatches": flag_mismatch,
        "first_mismatch_index": first_mismatch,
        "all_values_equal": count_equal
        and not any([time_mismatch, bid_mismatch, ask_mismatch, flag_mismatch]),
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document["all_values_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
