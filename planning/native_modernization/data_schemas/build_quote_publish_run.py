r"""Full pre-2026 quote publish run (DATA-QUERY residual item 1; DATA-INGESTION quote path).

Reads every reconciled quote part, publishes the combined table with ``publish_quote_dataset`` into a store
under the given directory, then reads the published dataset back and checks its row count against the
reconciliation ledger. Output carries counts, identities and timings only; no quote values.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=64G --time=03:00:00 \\
        .venv-x86/bin/python planning/native_modernization/data_schemas/build_quote_publish_run.py \\
        --parts logs/agents/data_scientist_engineer/2026-12-03_data_schemas/tick_parts \\
        --store logs/agents/data_scientist_engineer/2026-12-03_data_schemas/quote_store \\
        --out planning/native_modernization/data_schemas/quote_publish_pre2026.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RECON = HERE / "tick_reconciliation_pre2026.json"
INSTRUMENT_ID = "US100.cash"
SOURCE_ID = "mt5-tick"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.dataset as ds  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    from market_data.partitioned_bars import publish_quote_dataset

    files = sorted(args.parts.glob("quotes_part_*.parquet"))
    start = time.perf_counter()
    table = pa.concat_tables([pq.read_table(path) for path in files])
    read_seconds = time.perf_counter() - start

    start = time.perf_counter()
    published = publish_quote_dataset(
        table, args.store, instrument_id=INSTRUMENT_ID, source_id=SOURCE_ID
    )
    publish_seconds = time.perf_counter() - start

    readback = ds.dataset(
        args.store, format="parquet", partitioning="hive", ignore_prefixes=[".", "_"]
    )
    rows_published = int(readback.count_rows())
    expected = (
        json.loads(RECON.read_text(encoding="utf-8"))["reconciliation"]["converted_rows"]
        if RECON.exists()
        else None
    )
    document = {
        "ledger": "DATA-QUERY residual 1; DATA-INGESTION quote path (full pre-2026 quote publish)",
        "scope": "counts, identities and timings only; no quote values",
        "instrument_id": INSTRUMENT_ID,
        "source_id": SOURCE_ID,
        "part_files": len(files),
        "rows_read": int(table.num_rows),
        "rows_published_readback": rows_published,
        "published_identity": str(getattr(published, "identity", "")),
        "published_row_count": int(getattr(published, "row_count", -1)),
        "reconciliation_converted": expected,
        "matches_reconciliation": expected is not None and rows_published == int(expected),
        "read_seconds": round(read_seconds, 2),
        "publish_seconds": round(publish_seconds, 2),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document["matches_reconciliation"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
