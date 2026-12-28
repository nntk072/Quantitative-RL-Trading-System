#!/usr/bin/env python3
"""Quote spread over the training window, from the raw MT5 tick export.

The spread is ask minus bid in index points. Only raw ticks that pass the executable-quote rule
of the tick-coverage audit are counted: finite, positive, non-crossed bid and ask. Ticks are read
only before 2026-01-01, and the raw counts are checked against the coverage manifest before any
output is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from typing import Any

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray

from market_data.loading.bars import iter_ticks_chunks  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TICK_PATH = ROOT / "data" / "US100.cash_202412300105_202610162349.csv"
COVERAGE_MANIFEST = (
    ROOT / "evidence" / "research" / "tick_quote_coverage" / "coverage_manifest.json"
)
OUT_DIR = ROOT / "evidence" / "research" / "quote_spread_train2025"
TRAIN_START = pd.Timestamp("2024-12-30 00:00")
TRAIN_END_EXCLUSIVE = pd.Timestamp("2026-01-01 00:00")
FIRST_YEAR = 2024
N_MONTH_SLOTS = 24  # 2024-12 .. 2025-12 fit in slots 11..23; slots 0..10 stay empty
BIN_WIDTH = 0.01  # points; quantiles are reported to this resolution
MAX_SPREAD = 50.0  # points; spreads at or above this go to the overflow bin
N_BINS = round(MAX_SPREAD / BIN_WIDTH)
CHUNK_ROWS = 500_000


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_wall_clock(frame: pd.DataFrame) -> pd.Series:
    """Parse the MT5 date and time columns in the same format the coverage audit uses."""
    stamp = frame["date"].astype(str) + " " + frame["time"].astype(str)
    return pd.to_datetime(stamp, format="%Y.%m.%d %H:%M:%S.%f", errors="coerce")


def histogram_quantile(counts: NDArray[Any], q: float) -> float:
    """Return the ``q`` quantile in points from a binned count vector, or NaN in the overflow bin.

    The value is the lower edge of the bin that holds the quantile. Quotes sit on the bin edges,
    so the lower edge is the quote itself, rounded to the 0.01-point resolution.
    """
    total = counts.sum()
    if total == 0:
        return float("nan")
    index = int(np.searchsorted(np.cumsum(counts), q * total))
    if index >= N_BINS:
        return float("nan")
    return round(index * BIN_WIDTH, 2)


def main() -> int:
    """Read the training-window ticks, check the counts, and write the figure, tables and manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out = args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    expected = json.loads(COVERAGE_MANIFEST.read_text(encoding="utf-8"))
    expected_rows = int(expected["raw_tick_rows_in_training_window"])
    expected_invalid = int(expected["raw_tick_rows_without_valid_quote"])

    total = invalid = nonfinite = nonpositive = crossed = zero_spread = 0
    first_stamp = None
    last_stamp = None
    hist = np.zeros((N_MONTH_SLOTS, N_BINS + 1), dtype=np.int64)
    month_sum = np.zeros(N_MONTH_SLOTS)
    month_count = np.zeros(N_MONTH_SLOTS, dtype=np.int64)
    month_zero = np.zeros(N_MONTH_SLOTS, dtype=np.int64)
    month_min = np.full(N_MONTH_SLOTS, np.inf)
    month_max = np.full(N_MONTH_SLOTS, -np.inf)

    for chunk in iter_ticks_chunks(
        TICK_PATH, chunksize=CHUNK_ROWS, end_exclusive=TRAIN_END_EXCLUSIVE
    ):
        stamps = parse_wall_clock(chunk)
        keep = stamps.notna() & (stamps >= TRAIN_START) & (stamps < TRAIN_END_EXCLUSIVE)
        if not keep.any():
            continue
        rows = chunk.loc[keep]
        stamps = stamps.loc[keep]
        bid = pd.to_numeric(rows["bid"], errors="coerce").to_numpy(dtype=np.float64)
        ask = pd.to_numeric(rows["ask"], errors="coerce").to_numpy(dtype=np.float64)
        total += len(rows)
        first_stamp = stamps.min() if first_stamp is None else min(first_stamp, stamps.min())
        last_stamp = stamps.max() if last_stamp is None else max(last_stamp, stamps.max())

        finite = np.isfinite(bid) & np.isfinite(ask)
        positive = finite & (bid > 0.0) & (ask > 0.0)
        valid = positive & (ask >= bid)
        nonfinite += int((~finite).sum())
        nonpositive += int((finite & ~positive).sum())
        crossed += int((positive & (ask < bid)).sum())
        invalid += int((~valid).sum())

        spread = (ask - bid)[valid]
        slots = ((stamps.dt.year.to_numpy() - FIRST_YEAR) * 12 + stamps.dt.month.to_numpy() - 1)[
            valid
        ]
        zero_spread += int((spread == 0.0).sum())
        bins = np.minimum(np.floor(spread / BIN_WIDTH + 1e-9).astype(np.int64), N_BINS)
        flat = np.bincount(slots * (N_BINS + 1) + bins, minlength=N_MONTH_SLOTS * (N_BINS + 1))
        hist += flat.reshape(N_MONTH_SLOTS, N_BINS + 1)
        np.add.at(month_sum, slots, spread)
        np.add.at(month_count, slots, 1)
        np.add.at(month_zero, slots[spread == 0.0], 1)
        np.minimum.at(month_min, slots, spread)
        np.maximum.at(month_max, slots, spread)

    if total != expected_rows:
        raise SystemExit(f"read {total} training ticks, coverage manifest says {expected_rows}")
    if invalid != expected_invalid:
        raise SystemExit(f"{invalid} invalid quotes, coverage manifest says {expected_invalid}")
    valid_total = int(total - invalid)
    if int(month_count.sum()) != valid_total:
        raise SystemExit("monthly valid counts do not add up to the valid total")
    if first_stamp is None or last_stamp is None:
        raise SystemExit("no training ticks were read")
    if first_stamp < TRAIN_START or last_stamp >= TRAIN_END_EXCLUSIVE:
        raise SystemExit(f"ticks span {first_stamp} .. {last_stamp}: outside the training window")

    overall = hist.sum(axis=0)
    overall_median = histogram_quantile(overall, 0.5)
    overall_p90 = histogram_quantile(overall, 0.9)
    overall_p99 = histogram_quantile(overall, 0.99)
    overflow = int(overall[N_BINS])
    mean_spread = float(month_sum.sum() / valid_total)
    max_spread = float(np.max(month_max[month_count > 0]))
    min_spread = round(float(np.min(month_min[month_count > 0])), 4)
    max_spread = round(max_spread, 4)

    months = []
    for slot in range(N_MONTH_SLOTS):
        if month_count[slot] == 0:
            continue
        year = FIRST_YEAR + slot // 12
        month = slot % 12 + 1
        counts = hist[slot]
        months.append(
            {
                "month": f"{year}-{month:02d}",
                "valid_quote_ticks": int(month_count[slot]),
                "median_points": histogram_quantile(counts, 0.5),
                "p90_points": histogram_quantile(counts, 0.9),
                "p99_points": histogram_quantile(counts, 0.99),
                "mean_points": round(float(month_sum[slot] / month_count[slot]), 4),
                "max_points": round(float(month_max[slot]), 4),
                "zero_spread_share": float(month_zero[slot] / month_count[slot]),
                "overflow_ticks_ge_50_points": int(counts[N_BINS]),
            }
        )
    month_frame = pd.DataFrame(months)
    month_frame.to_csv(out / "tables" / "quote_spread_by_month.csv", index=False)

    summary = {
        "training_window": f"{TRAIN_START} to {TRAIN_END_EXCLUSIVE} (exclusive)",
        "raw_tick_rows": int(total),
        "valid_two_sided_quotes": valid_total,
        "invalid_quote_rows": int(invalid),
        "invalid_nonfinite": nonfinite,
        "invalid_nonpositive": nonpositive,
        "invalid_crossed": crossed,
        "valid_zero_spread_ticks": zero_spread,
        "valid_zero_spread_share": zero_spread / valid_total,
        "spread_points_min": min_spread,
        "spread_points_median": overall_median,
        "spread_points_p90": overall_p90,
        "spread_points_p99": overall_p99,
        "spread_points_mean": round(mean_spread, 4),
        "spread_points_max": max_spread,
        "overflow_ticks_ge_50_points": overflow,
        "first_tick": str(first_stamp),
        "last_tick": str(last_stamp),
    }
    pd.Series(summary).to_csv(out / "tables" / "quote_spread_summary.csv", header=["value"])

    display_cap = histogram_quantile(overall, 0.995)
    if np.isnan(display_cap):
        display_cap = MAX_SPREAD
    edges = np.arange(0, display_cap + BIN_WIDTH, BIN_WIDTH)
    shown = overall[: len(edges) - 1]
    fig, (ax_hist, ax_month) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    ax_hist.bar(edges[:-1], shown, width=BIN_WIDTH, align="edge", color="#2a6fbb", linewidth=0)
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Quote spread (index points)")
    ax_hist.set_ylabel("Valid ticks (log scale)")
    ax_hist.set_title(
        f"Distribution up to the 99.5th percentile ({display_cap:.2f} points)", fontsize=10
    )
    ax_hist.annotate(
        f"{int(overall[len(shown) :].sum()):,} ticks above display limit",
        xy=(0.02, 0.95),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=8,
    )
    labels = [pd.Period(str(m["month"])).strftime("%b %Y") for m in months]
    x = np.arange(len(months))
    ax_month.plot(x, month_frame["median_points"], "o-", color="#2a6fbb", label="Median")
    ax_month.plot(x, month_frame["p90_points"], "s-", color="#888888", label="90th percentile")
    ax_month.plot(x, month_frame["p99_points"], "^-", color="#b5442b", label="99th percentile")
    ax_month.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    ax_month.set_ylabel("Quote spread (index points)")
    ax_month.set_title("Monthly spread quantiles", fontsize=10)
    ax_month.legend(frameon=False, fontsize=8)
    fig.savefig(out / "figures" / "quote_spread_distribution.png", dpi=160)
    plt.close(fig)

    manifest = {
        "schema": "quote spread, training window v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/market_data/export_training_quote_spread.py",
        "producer_sha256": sha256(Path(__file__)),
        "input": {"path": str(TICK_PATH.relative_to(ROOT)), "sha256": sha256(TICK_PATH)},
        "coverage_manifest_checked": {
            "raw_tick_rows_in_training_window": expected_rows,
            "raw_tick_rows_without_valid_quote": expected_invalid,
        },
        "summary": summary,
        "outputs": {
            str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
