#!/usr/bin/env python3
"""Build the training-window tick cache from the raw MT5 tick export.

Ticks at or after 2026-01-01 (source clock) are excluded while the file is read, and the
cache identity records the 2024-12-30 to 2025-12-31 window and the source hash. After the
build, the cache is verified against the tick-coverage audit: its row count must equal the
raw training-window tick count, and its first and last stamps must lie inside the window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from configuration import load_config
from market_data.loading.ticks import build_tick_book
from market_data.splits.definitions import get_training_window_config, inclusive_date_exclusive_end

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data" / "US100.cash_202412300105_202610162349.csv"
CACHE = (
    ROOT
    / "cache"
    / "train_test_2025_2026"
    / "training"
    / "US100.cash_ticks_v8-source-clock-quotes_train2025.parquet"
)
COVERAGE_MANIFEST = (
    ROOT / "evidence" / "research" / "tick_quote_coverage" / "coverage_manifest.json"
)
TZ = "Europe/Helsinki"


def verify(
    cache: Path, expected_rows: int, start: pd.Timestamp, end_exclusive: pd.Timestamp
) -> dict[str, object]:
    """Check row count and the wall-clock window of the written cache."""
    stamps = pq.read_table(cache, columns=["ts_ns"]).column("ts_ns").to_numpy()
    wall = pd.to_datetime(stamps, unit="ns", utc=True).tz_convert(TZ).tz_localize(None)
    result = {
        "rows": int(len(stamps)),
        "expected_rows": expected_rows,
        "first_wall_clock": str(wall.min()),
        "last_wall_clock": str(wall.max()),
    }
    if len(stamps) != expected_rows:
        raise SystemExit(f"row count {len(stamps)} differs from audit count {expected_rows}")
    if wall.min() < start or wall.max() >= end_exclusive:
        raise SystemExit(f"cache spans {wall.min()} .. {wall.max()}: outside the training window")
    return result


def main() -> int:
    """Build the cache if absent (or when forced), then verify it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    first_date, last_date = get_training_window_config(load_config())
    end_exclusive = inclusive_date_exclusive_end(last_date, None)
    build_tick_book(
        args.source,
        tz=TZ,
        cache_path=args.cache,
        force=args.force,
        start_inclusive=first_date,
        end_exclusive=end_exclusive,
        end_date_inclusive=last_date,
        source_clock_model="europe_helsinki",
    )
    expected = json.loads(COVERAGE_MANIFEST.read_text(encoding="utf-8"))[
        "raw_tick_rows_in_training_window"
    ]
    result = verify(args.cache, int(expected), pd.Timestamp(first_date), end_exclusive)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
