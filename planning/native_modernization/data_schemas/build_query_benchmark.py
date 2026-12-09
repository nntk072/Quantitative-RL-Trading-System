r"""Query-path benchmark over the reconciled pre-2026 quote Parquet (DATA-QUERY item 4).

Compares the current read path (DuckDB ``read_parquet``, as ``market_data/dataset_sql.py`` uses it)
with a Polars lazy scan on the same two queries. Each path runs in its own subprocess so peak RSS is
per path. Output is counts and timings only; no market values are reported.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=02:00:00 \\
        .venv-x86/bin/python planning/native_modernization/data_schemas/build_query_benchmark.py \\
        --parts logs/agents/data_scientist_engineer/2026-12-03_data_schemas/tick_parts \\
        --out planning/native_modernization/data_schemas/query_benchmark_pre2026.json
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

QUERIES = {
    "per_day_count_and_spread": "daily",
    "one_month_filter_mean_bid": "month",
}
REPEATS = 3


def _signature(query: str, rows: list[Any]) -> dict[str, Any]:
    """Result signature compared across paths: groups and totals, never per-row values."""
    if query == "daily":
        return {"groups": len(rows), "total_rows": int(sum(int(r[1]) for r in rows))}
    count, mean = rows[0]
    return {"groups": len(rows), "total_rows": int(count), "mean_bid": round(float(mean), 9)}


def _run_duckdb(glob: str, query: str) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads TO 8")
    con.execute("SET TimeZone TO 'UTC'")
    if query == "daily":
        sql = (
            "SELECT CAST(event_time AS DATE) d, count(*) n, avg(ask - bid) spread "
            f"FROM read_parquet('{glob}') WHERE bid IS NOT NULL AND ask IS NOT NULL GROUP BY d"
        )
    else:
        sql = (
            "SELECT count(*) n, avg(bid) m FROM read_parquet("
            f"'{glob}') WHERE event_time >= TIMESTAMP '2025-06-01' "
            "AND event_time < TIMESTAMP '2025-07-01' AND bid IS NOT NULL"
        )
    rows = con.execute(sql).fetchall()
    return _signature(query, rows)


def _run_polars(glob: str, query: str) -> dict[str, Any]:
    import polars as pl

    lf = pl.scan_parquet(glob)
    if query == "daily":
        out = (
            lf.filter(pl.col("bid").is_not_null() & pl.col("ask").is_not_null())
            .group_by(pl.col("event_time").dt.date().alias("d"))
            .agg(pl.len().alias("n"), (pl.col("ask") - pl.col("bid")).mean().alias("spread"))
            .collect()
        )
    else:
        out = (
            lf.filter(
                pl.col("bid").is_not_null()
                & (pl.col("event_time") >= pl.lit("2025-06-01").str.to_datetime(time_zone="UTC"))
                & (pl.col("event_time") < pl.lit("2025-07-01").str.to_datetime(time_zone="UTC"))
            )
            .select(pl.len().alias("n"), pl.col("bid").mean().alias("m"))
            .collect()
        )
    return _signature(query, out.rows())


def _child(path: str, query: str, glob: str) -> None:
    start = time.perf_counter()
    rows = _run_duckdb(glob, query) if path == "duckdb" else _run_polars(glob, query)
    elapsed = time.perf_counter() - start
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({"seconds": elapsed, "peak_rss_mb": peak_mb, "signature": rows}))


def _driver(parts: Path, out: Path) -> int:
    glob = str(parts / "quotes_part_*.parquet")
    results: dict[str, dict[str, Any]] = {}
    for query in QUERIES:
        results[query] = {}
        for path in ("duckdb", "polars"):
            runs = []
            for _ in range(REPEATS):
                proc = subprocess.run(
                    [sys.executable, __file__, "--child", path, QUERIES[query], glob],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                runs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            results[query][path] = {
                "median_seconds": statistics.median(r["seconds"] for r in runs),
                "peak_rss_mb": max(r["peak_rss_mb"] for r in runs),
                "signature": runs[0]["signature"],
                "repeats": REPEATS,
            }
    for query in QUERIES:
        a, b = (results[query][path]["signature"] for path in ("duckdb", "polars"))
        exact = a["groups"] == b["groups"] and a["total_rows"] == b["total_rows"]
        means_close = "mean_bid" not in a or math.isclose(
            a["mean_bid"], b["mean_bid"], rel_tol=1e-9
        )
        results[query]["paths_agree"] = bool(exact and means_close)
        results[query]["agreement_rule"] = "groups and row totals exact; mean_bid within rel 1e-9"
    document = {
        "ledger": "DATA-QUERY benchmark (item 4)",
        "scope": "pre-2026 reconciled quote parts; counts and timings only",
        "current_path": "duckdb read_parquet (market_data/dataset_sql.py)",
        "results": results,
    }
    out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return _driver(args.parts, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
