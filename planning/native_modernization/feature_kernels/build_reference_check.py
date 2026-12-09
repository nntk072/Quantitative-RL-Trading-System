r"""Extended-precision reference for the rolling kernels on the full pre-2026 M1 closes (FEATURE-KERNELS).

Replaces the unpinned tolerance with a bound stated before the run. For each symbol and window, the reference is a
two-pass rolling mean, sample std, min and max in numpy longdouble (80-bit on x86_64). Polars and pandas are each
compared to the reference. Pre-stated acceptance bound (absolute, price points): |error| <= 1e-9 * max(1, |ref|)
for every statistic of both implementations. The run is accepted only if every statistic meets the bound; any
failure is reported as is, not tolerated.

    srun --immediate=60 --partition=batch-skl --cpus-per-task=8 --mem=32G --time=01:00:00 \\
        .venv-x86/bin/python planning/native_modernization/feature_kernels/build_reference_check.py \\
        --raw-dir /scratch/work/nguyenl37/Quantitative-RL-Trading-System/data \\
        --out planning/native_modernization/feature_kernels/reference_check_pre2026.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

M1_FILES = {
    "US100.cash": "US100.cash_M1_202412300105_202610162349.csv",
    "US500.cash": "US500.cash_M1_202412300105_202610162349.csv",
}
WINDOWS = (5, 20, 60, 390)
BOUND_RELATIVE = 1e-9  # pre-stated before the run; see the module docstring


def _pre2026_close(path: Path) -> np.ndarray[Any, Any]:
    import pandas as pd

    frame = pd.read_csv(path, sep="\t", usecols=["<DATE>", "<CLOSE>"])
    keep = frame["<DATE>"].astype(str) < "2026.01.01"
    return frame.loc[keep, "<CLOSE>"].to_numpy(dtype=np.float64)


def _reference(values: np.ndarray[Any, Any], window: int) -> dict[str, np.ndarray[Any, Any]]:
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(values.astype(np.longdouble), window)
    mean = windows.mean(axis=1, dtype=np.longdouble)
    centred = windows - mean[:, None]
    var = (centred * centred).sum(axis=1, dtype=np.longdouble) / np.longdouble(window - 1)
    pad = np.full(window - 1, np.nan)
    return {
        "mean": np.concatenate([pad, mean.astype(np.float64)]),
        "std": np.concatenate([pad, np.sqrt(var).astype(np.float64)]),
        "min": np.concatenate([pad, windows.min(axis=1).astype(np.float64)]),
        "max": np.concatenate([pad, windows.max(axis=1).astype(np.float64)]),
    }


def _errors(
    got: dict[str, np.ndarray[Any, Any]], ref: dict[str, np.ndarray[Any, Any]]
) -> dict[str, dict[str, float]]:
    out = {}
    for name, want in ref.items():
        mine = got[name]
        both = ~np.isnan(mine) & ~np.isnan(want)
        nulls_ok = bool(np.array_equal(np.isnan(mine), np.isnan(want)))
        scale = np.maximum(1.0, np.abs(want[both]))
        rel = np.abs(mine[both] - want[both]) / scale
        out[name] = {
            "max_relative_error": float(rel.max()) if both.any() else 0.0,
            "nulls_match": nulls_ok,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import pandas as pd

    from features.kernels.polars_rolling import rolling_frame

    results: dict[str, Any] = {}
    for symbol, name in M1_FILES.items():
        values = _pre2026_close(args.raw_dir / name)
        per_window = {}
        for window in WINDOWS:
            ref = _reference(values, window)
            polars_frame = rolling_frame(values, window, window)
            got_polars = {k: polars_frame[k].to_numpy() for k in ("mean", "std", "min", "max")}
            series = pd.Series(values).rolling(window, min_periods=window)
            got_pandas = {
                "mean": series.mean().to_numpy(),
                "std": series.std().to_numpy(),
                "min": series.min().to_numpy(),
                "max": series.max().to_numpy(),
            }
            per_window[str(window)] = {
                "polars": _errors(got_polars, ref),
                "pandas": _errors(got_pandas, ref),
            }
        results[symbol] = {"rows_pre2026": int(len(values)), "windows": per_window}

    worst = max(
        e["max_relative_error"]
        for r in results.values()
        for w in r["windows"].values()
        for impl in w.values()
        for e in impl.values()
    )
    nulls = all(
        e["nulls_match"]
        for r in results.values()
        for w in r["windows"].values()
        for impl in w.values()
        for e in impl.values()
    )
    document = {
        "ledger": "FEATURE-KERNELS reference check (extended precision, pre-stated bound)",
        "scope": "M1 close, rows before 2026-01-01; error magnitudes only, no prices",
        "reference": "numpy longdouble two-pass rolling statistics",
        "bound_relative": BOUND_RELATIVE,
        "worst_relative_error": worst,
        "all_nulls_match": nulls,
        "accepted": bool(worst <= BOUND_RELATIVE and nulls),
        "results": results,
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: document[k] for k in ("worst_relative_error", "all_nulls_match", "accepted")},
            indent=1,
        )
    )
    return 0 if document["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
