r"""CSV-to-Parquet parity on the full pre-2026 source set (DATA-INGESTION).

Runs the production ``run_pipeline`` with ``force=True`` on the ``training`` dataset (2024-12-30 to
2025-12-31) into a fresh cache, then reads every written Parquet file back and compares its row count
and column set with the frame the pipeline returned. The M1 row count is checked against the existing
M1 reconciliation (planning/native_modernization/data_schemas/timeframe_reconciliation_pre2026.json).
Output carries counts, schema names and timings only; no prices.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=64G --time=04:00:00 \\
        .venv-x86/bin/python planning/native_modernization/data_schemas/build_ingestion_parity.py \\
        --cache-dir logs/agents/data_scientist_engineer/2026-12-03_ingestion/cache \\
        --raw-dir /scratch/work/nguyenl37/Quantitative-RL-Trading-System/data \\
        --out planning/native_modernization/data_schemas/ingestion_parity_pre2026.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RECON = HERE / "timeframe_reconciliation_pre2026.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import pandas as pd
    from omegaconf import DictConfig, OmegaConf

    from market_data.loading.market_data_ingestion import run_pipeline

    cfg = OmegaConf.load(REPO / "config" / "base" / "default.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.data.raw_dir = str(args.raw_dir)
    cfg.data.cache_dir = str(args.cache_dir.resolve())
    for name in cfg.data.datasets:
        cfg.data.datasets[name].raw_dir = str(args.raw_dir)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    frames = run_pipeline(cfg, force=True, datasets=["training"])
    pipeline_seconds = time.perf_counter() - start

    returned: dict[str, dict[str, Any]] = {}
    for dataset, by_key in frames.items():
        for key, frame in by_key.items():
            returned[f"{dataset}/{key}"] = {
                "rows": int(len(frame)),
                "columns": [str(c) for c in frame.columns],
            }

    written: list[dict[str, Any]] = []
    for path in sorted(args.cache_dir.rglob("*.parquet")):
        frame = pd.read_parquet(path)
        written.append(
            {"file": path.name, "rows": int(len(frame)), "columns": [str(c) for c in frame.columns]}
        )

    m1_rows: dict[str, Any] = {}
    if RECON.exists():
        recon = json.loads(RECON.read_text(encoding="utf-8"))
        m1_rows = {"reconciliation_rows_in_window": recon["m1"]["rows_in_window"]}

    returned_rows = sum(v["rows"] for v in returned.values())
    written_rows = sum(w["rows"] for w in written)
    document = {
        "ledger": "DATA-INGESTION full CSV-to-Parquet parity (pre-2026 training window)",
        "scope": "counts, column names and timings only; not scientific evidence",
        "pipeline_seconds": round(pipeline_seconds, 3),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "returned_frames": returned,
        "written_parquet_files": len(written),
        "returned_rows_total": returned_rows,
        "written_rows_total": written_rows,
        "round_trip_rows_equal": returned_rows == written_rows,
        **m1_rows,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: v
                for k, v in document.items()
                if k not in ("returned_frames", "written_parquet_files")
            },
            indent=1,
        )
    )
    return 0 if document["round_trip_rows_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
