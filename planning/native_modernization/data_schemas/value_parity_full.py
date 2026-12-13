r"""Value-level parity over the full pre-2026 window: raw MT5 tick export vs published quote Parquet (B5).

Single pass. Source rows dated before 2026-01-01 (Helsinki-local) are read in chunks, localized with Europe/Helsinki
(rows that are nonexistent or ambiguous are counted as ``unlocalized``, never dropped), converted to UTC milliseconds,
and kept in source order with their row index. Published rows (all parts) are read once with their source_sequence.
Both sides are ordered by (time, source order) and compared element-wise on time, bid, ask and flags; NaN equals NaN.
Output: counts and mismatch counts only; no prices in the JSON.

    srun --jobid=22067819 --overlap -N1 -n1 -c4 --mem=16G \
        .venv-x86/bin/python planning/native_modernization/data_schemas/value_parity_full.py \
        --source data/US100.cash_202412300105_202610162349.csv --parts <published tick_parts dir> \
        --out planning/native_modernization/data_schemas/value_parity_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]

CUTOFF = "2026.01.01"


def _source_arrays(path: Path) -> dict[str, Any]:
    times, bids, asks, flags, unlocalized, rows = [], [], [], [], 0, 0
    reader = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        usecols=["<DATE>", "<TIME>", "<BID>", "<ASK>", "<FLAGS>"],
        chunksize=2_000_000,
        keep_default_na=False,
    )
    for chunk in reader:
        chunk = chunk[chunk["<DATE>"] < CUTOFF]
        if chunk.empty:
            continue
        rows += len(chunk)
        local = pd.to_datetime(
            chunk["<DATE>"] + " " + chunk["<TIME>"], format="%Y.%m.%d %H:%M:%S.%f", errors="coerce"
        )
        local = local.where(
            local.notna(),
            pd.to_datetime(
                chunk["<DATE>"] + " " + chunk["<TIME>"], format="%Y.%m.%d %H:%M:%S", errors="coerce"
            ),
        )
        aware = local.dt.tz_localize("Europe/Helsinki", ambiguous="NaT", nonexistent="NaT")
        ok = aware.notna().to_numpy()
        unlocalized += int((~ok).sum())
        ms = (aware[ok].dt.tz_convert("UTC").astype("int64") // 1_000_000).to_numpy()
        times.append(ms)
        bids.append(pd.to_numeric(chunk["<BID>"], errors="coerce")[ok].to_numpy(dtype=np.float64))
        asks.append(pd.to_numeric(chunk["<ASK>"], errors="coerce")[ok].to_numpy(dtype=np.float64))
        flg = (
            pd.to_numeric(chunk["<FLAGS>"].replace("", "0"), errors="coerce")
            .fillna(0)[ok]
            .to_numpy(dtype=np.int64)
        )
        flags.append(flg)
    return {
        "time_ms": np.concatenate(times) if times else np.empty(0, np.int64),
        "bid": np.concatenate(bids) if bids else np.empty(0),
        "ask": np.concatenate(asks) if asks else np.empty(0),
        "flags": np.concatenate(flags) if flags else np.empty(0, np.int64),
        "rows": rows,
        "unlocalized": unlocalized,
    }


def _published_arrays(parts: Path) -> dict[str, np.ndarray[Any, Any]]:
    t, b, a, f, seq = [], [], [], [], []
    for path in sorted(parts.glob("quotes_part_*.parquet")):
        table = pq.read_table(
            path, columns=["event_time", "bid", "ask", "source_flags", "source_sequence"]
        )
        t.append(table["event_time"].cast("int64").to_numpy() // 1_000_000)
        b.append(table["bid"].to_pandas().to_numpy(dtype=np.float64, na_value=np.nan))
        a.append(table["ask"].to_pandas().to_numpy(dtype=np.float64, na_value=np.nan))
        f.append(table["source_flags"].to_numpy().astype(np.int64))
        seq.append(table["source_sequence"].to_numpy())
    return {
        "time_ms": np.concatenate(t),
        "bid": np.concatenate(b),
        "ask": np.concatenate(a),
        "flags": np.concatenate(f),
        "seq": np.concatenate(seq),
    }


def _same(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> int:
    both_nan = np.isnan(x) & np.isnan(y)
    equal = (x == y) | both_nan
    return int((~equal).sum())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    src = _source_arrays(args.source)
    pub = _published_arrays(args.parts)
    src_order = np.argsort(src["time_ms"], kind="stable")
    pub_order = np.lexsort((pub["seq"], pub["time_ms"]))
    s = {k: src[k][src_order] for k in ("time_ms", "bid", "ask", "flags")}
    p = {k: pub[k][pub_order] for k in ("time_ms", "bid", "ask", "flags")}
    counts_equal = len(s["time_ms"]) == len(p["time_ms"])
    n = min(len(s["time_ms"]), len(p["time_ms"]))
    time_mm = int((s["time_ms"][:n] != p["time_ms"][:n]).sum())
    bid_mm = _same(s["bid"][:n], p["bid"][:n])
    ask_mm = _same(s["ask"][:n], p["ask"][:n])
    flag_mm = int((s["flags"][:n] != p["flags"][:n]).sum())
    document = {
        "ledger": "B5 value-level parity, full pre-2026 window (DATA-SCHEMAS / DATA-INGESTION)",
        "scope": "counts and mismatch counts only; no prices written",
        "cutoff_helsinki_local": CUTOFF,
        "source_rows_before_cutoff": src["rows"],
        "source_unlocalized": src["unlocalized"],
        "source_localized": int(len(s["time_ms"])),
        "published_rows": int(len(p["time_ms"])),
        "row_counts_equal": counts_equal,
        "time_mismatches": time_mm,
        "bid_mismatches": bid_mm,
        "ask_mismatches": ask_mm,
        "flag_mismatches": flag_mm,
        "all_values_equal": counts_equal
        and src["unlocalized"] == 0
        and not any([time_mm, bid_mm, ask_mm, flag_mm]),
    }
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document["all_values_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
