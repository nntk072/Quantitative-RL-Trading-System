#!/usr/bin/env python3
"""Passive price benchmark over a chosen window of the M1 cache.

Close-to-close path of US100.cash over the training interval by default, or over a later
window given with ``--start`` and ``--end`` (inclusive dates). The benchmark has no
policy, costs, financing or account limits. A window that reaches 2026 is exposed, so its
manifest records it as descriptive only. The window guard checks the cache span before any
figure or number is produced.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from typing import Any

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from artifacts.identity import file_sha256
from configuration import load_config
from market_data.splits.definitions import get_training_window_config, inclusive_date_exclusive_end

ROOT = Path(__file__).resolve().parents[3]
CACHE = (
    ROOT
    / "cache"
    / "train_test_2025_2026"
    / "training"
    / "US100.cash_M1_v5-exchange-session-clock.parquet"
)
OUT_DIR = ROOT / "evidence" / "research" / "passive_benchmark_train2025"


def drawdown_summary(close: pd.Series) -> dict[str, Any]:
    """Return the close-to-close path summary, including the largest peak-to-trough fall."""
    running_peak = close.cummax()
    drawdown = close / running_peak - 1.0
    trough_time = drawdown.idxmin()
    peak_time = close.loc[:trough_time].idxmax()
    return {
        "first_close_time": str(close.index[0]),
        "first_close": float(close.iloc[0]),
        "last_close_time": str(close.index[-1]),
        "last_close": float(close.iloc[-1]),
        "price_return": float(close.iloc[-1] / close.iloc[0] - 1.0),
        "max_drawdown": float(drawdown.min()),
        "peak_time": str(peak_time),
        "peak_close": float(close.loc[peak_time]),
        "trough_time": str(trough_time),
        "trough_close": float(close.loc[trough_time]),
        "bars": int(len(close)),
    }


def main() -> int:
    """Write the benchmark summary table, path CSV, figure and manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--start", default=None, help="First date of the window, YYYY-MM-DD")
    parser.add_argument(
        "--end", default=None, help="Last date of the window, YYYY-MM-DD, inclusive"
    )
    parser.add_argument(
        "--csv", type=Path, default=None, help="Raw M1 CSV, for windows beyond the training cache"
    )
    args = parser.parse_args()
    out = args.out
    first_date, last_date = get_training_window_config(load_config())
    train_start = pd.Timestamp(first_date)
    train_end_exclusive = inclusive_date_exclusive_end(last_date, None)
    window_start = pd.Timestamp(args.start) if args.start else train_start
    window_end_exclusive = (
        pd.Timestamp(args.end) + pd.Timedelta(days=1) if args.end else train_end_exclusive
    )
    exposed = window_end_exclusive > train_end_exclusive
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    source = (ROOT / args.csv).resolve() if args.csv is not None else CACHE
    if args.csv is not None:
        raw = pd.read_csv(args.csv, sep="\t")
        raw.columns = [str(c).strip("<>").lower() for c in raw.columns]
        stamp = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
        frame = pd.DataFrame({"close": raw["close"].to_numpy()}, index=pd.DatetimeIndex(stamp))
    else:
        frame = pd.read_parquet(CACHE)
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame = frame.set_index(pd.DatetimeIndex(frame["datetime"]))
    frame = frame.sort_index()
    index = pd.DatetimeIndex(frame.index)
    stamps = index.tz_localize(None) if index.tz is not None else index
    close = pd.Series(frame["close"].to_numpy(dtype=float), index=stamps, name="close")
    close = close[(close.index >= window_start) & (close.index < window_end_exclusive)]
    if close.empty:
        raise SystemExit(f"no M1 closes between {window_start} and {window_end_exclusive}")

    summary = drawdown_summary(close)
    pd.DataFrame([summary]).T.rename(columns={0: "value"}).to_csv(
        out / "tables" / "passive_benchmark_summary.csv"
    )
    path = pd.DataFrame(
        {
            "close": close,
            "index_100": 100.0 * close / close.iloc[0],
            "drawdown": close / close.cummax() - 1.0,
        }
    )
    path.to_csv(out / "tables" / "passive_benchmark_path.csv")

    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    peak_at: Any = pd.Timestamp(str(summary["peak_time"]))
    trough_at: Any = pd.Timestamp(str(summary["trough_time"]))
    peak_close: Any = float(summary["peak_close"])
    trough_close: Any = float(summary["trough_close"])
    ax.plot(close.index, close.to_numpy(), color="#2a6fbb", linewidth=0.8)
    ax.plot(peak_at, peak_close, "o", color="#444444")
    ax.plot(
        trough_at,
        trough_close,
        "o",
        color="#b5442b",
    )
    ax.annotate(
        f"Peak {peak_close:,.2f}",
        (peak_at, peak_close),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8,
    )
    ax.annotate(
        f"Trough {trough_close:,.2f}",
        (trough_at, trough_close),
        xytext=(8, -12),
        textcoords="offset points",
        fontsize=8,
    )
    ax.set_ylabel("US100 close (index points)")
    fig.savefig(out / "figures" / "passive_benchmark_path.png", dpi=160)
    plt.close(fig)

    manifest = {
        "schema": "passive benchmark, window v2",
        "window": {"start": str(window_start), "end_exclusive": str(window_end_exclusive)},
        "use": "descriptive_only_exposed_interval" if exposed else "training_interval",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/market_data/export_passive_benchmark.py",
        "producer_sha256": file_sha256(Path(__file__)),
        "input": {"path": str(source.relative_to(ROOT)), "sha256": file_sha256(source)},
        "summary": summary,
        "outputs": {
            str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
