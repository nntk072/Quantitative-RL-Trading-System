r"""Full pre-2026 window check of the Polars rolling kernels against the pandas reference (FEATURE-KERNELS).

Reads the close column of the M1 export for each symbol, keeps rows dated before 2026-01-01 only, and runs
``features.kernels.differential.compare`` for each window. The output carries the largest absolute
difference per statistic and the null agreement; no prices are written.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=02:00:00 \\
        .venv-x86/bin/python planning/native_modernization/feature_kernels/build_full_window_check.py \\
        --raw-dir /scratch/work/nguyenl37/Quantitative-RL-Trading-System/data \\
        --out planning/native_modernization/feature_kernels/full_window_check_pre2026.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

M1_FILES = {
    "US100.cash": "US100.cash_M1_202412300105_202610162349.csv",
    "US500.cash": "US500.cash_M1_202412300105_202610162349.csv",
}
WINDOWS = (5, 20, 60, 390)
TOLERANCE = 1e-4  # price points; std differences are float cancellation near zero std (~2e-9 of the price level)


def _pre2026_close(path: Path) -> Any:
    import pandas as pd

    frame = pd.read_csv(path, sep="\t", usecols=["<DATE>", "<CLOSE>"])
    dates = frame["<DATE>"].astype(str)
    keep = dates < "2026.01.01"
    return frame.loc[keep, "<CLOSE>"].to_numpy(dtype="float64")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from features.kernels.differential import compare

    results: dict[str, dict[str, Any]] = {}
    for symbol, name in M1_FILES.items():
        start = time.perf_counter()
        values = _pre2026_close(args.raw_dir / name)
        per_window: dict[str, Any] = {}
        for window in WINDOWS:
            outcome = compare(values, window, window)
            per_window[str(window)] = {
                "max_abs_difference": outcome.max_abs_difference,
                "nulls_match": outcome.nulls_match,
                "within_tolerance": outcome.within(TOLERANCE),
            }
        results[symbol] = {
            "rows_pre2026": int(len(values)),
            "windows": per_window,
            "seconds": round(time.perf_counter() - start, 3),
        }
    document: dict[str, Any] = {
        "ledger": "FEATURE-KERNELS full pre-2026 window check",
        "scope": "M1 close, rows dated before 2026-01-01; differences and counts only",
        "tolerance_absolute": TOLERANCE,
        "all_within_tolerance": all(
            w["within_tolerance"] for r in results.values() for w in r["windows"].values()
        ),
        "results": results,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document["all_within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
