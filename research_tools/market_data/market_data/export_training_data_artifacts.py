#!/usr/bin/env python3
"""Export training-window data artifacts from repository producers.

Inputs are restricted to the training window (source wall-clock 2024-12-30 00:00 to
2025-12-31 23:59). Any row outside that window aborts the export, so no testing-window
row can reach a figure or table. Figures come from the repository's dataset-profile and
exploration plotters. The quote-completeness table comes from the tick-coverage audit
output, and the identity table from the raw data manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from artifacts.identity import file_sha256
from configuration import load_config
from evaluation.plotting.data.dataset_profile import (  # noqa: E402
    bar_quality_summary,
    log_returns_pct,
    plot_bars_per_day_and_gaps,
    plot_return_shape,
)
from evaluation.plotting.data.exploration import (  # noqa: E402
    plot_coverage_calendar,
    plot_session_profile,
)
from market_data.splits.definitions import get_training_window_config, inclusive_date_exclusive_end

ROOT = Path(__file__).resolve().parents[3]
TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
CACHE_DIR = ROOT / "cache" / "train_test_2025_2026" / "training"
COVERAGE_CSV = ROOT / "evidence" / "research" / "tick_quote_coverage" / "minute_quote_coverage.csv"
COVERAGE_MANIFEST = (
    ROOT / "evidence" / "research" / "tick_quote_coverage" / "coverage_manifest.json"
)
IDENTITY_JSON = ROOT / "evidence" / "research" / "data_identity" / "raw_data_manifest.json"
OUT_DIR = ROOT / "evidence" / "research" / "data_artifacts_train2025"


def training_window() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the configured training window as ``(start, end_exclusive)`` wall-clock times."""
    first_date, last_date = get_training_window_config(load_config())
    return pd.Timestamp(first_date), inclusive_date_exclusive_end(last_date, None)


def assert_training_window(index: pd.DatetimeIndex, label: str) -> None:
    """Abort when any stamp falls outside the training window."""
    if len(index) == 0:
        raise SystemExit(f"{label}: no rows")
    if index.tz is not None:
        index = index.tz_localize(
            None
        )  # compare source wall-clock labels, as the window is defined
    train_start, train_end_exclusive = training_window()
    if index.min() < train_start or index.max() >= train_end_exclusive:
        raise SystemExit(
            f"{label}: rows outside the training window "
            f"({index.min()} .. {index.max()}); refusing to export"
        )


def load_bars(path: Path) -> pd.DataFrame:
    """Load one training-cache bar file with a datetime index."""
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.set_index(pd.DatetimeIndex(frame["datetime"]))
    frame = frame.sort_index()
    assert_training_window(pd.DatetimeIndex(frame.index), path.name)
    return frame


def bar_cache_path(timeframe: str) -> Path:
    """Return the training cache file for ``timeframe`` (v5 exchange-session clock)."""
    matches = sorted(CACHE_DIR.glob(f"US100.cash_{timeframe}_v5-exchange-session-clock.parquet"))
    if len(matches) != 1:
        raise SystemExit(f"expected one training cache for {timeframe}, found {len(matches)}")
    return matches[0]


def export_bar_quality(out: Path) -> dict[str, Any]:
    """Write the per-timeframe bar quality table and return the M1 bars."""
    bars = {tf: load_bars(bar_cache_path(tf)) for tf in TIMEFRAMES}
    table = bar_quality_summary({f"US100.cash {tf}": frame for tf, frame in bars.items()})
    table.to_csv(out / "tables" / "bar_quality_training.csv")
    return {"m1": bars["M1"], "inputs": {tf: bar_cache_path(tf).name for tf in TIMEFRAMES}}


def export_m1_figures(out: Path, m1: pd.DataFrame) -> list[str]:
    """Write the M1 training figures from the repository's plotters, one file each."""
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "log_return_dist.png").unlink(missing_ok=True)  # superseded by the clipped panel
    panels = {
        "coverage_calendar.png": plot_coverage_calendar(m1, out_path=None, dpi=160),
        "session_profile.png": plot_session_profile(m1, out_path=None, dpi=160),
        "bars_per_day_and_gaps.png": plot_bars_per_day_and_gaps(
            m1, title="US100.cash M1, training window"
        ),
        "log_return_distribution.png": plot_return_shape(log_returns_pct(m1["close"]), title=""),
    }
    for name, fig in panels.items():
        fig.savefig(figures / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return sorted(panels)


def export_quote_completeness(out: Path) -> dict[str, Any]:
    """Write the monthly quote-completeness table and figure from the training audit."""
    minutes = pd.read_csv(COVERAGE_CSV, parse_dates=["bar_open_source_wall_clock"])
    assert_training_window(pd.DatetimeIndex(minutes["bar_open_source_wall_clock"]), "coverage")
    minutes["month"] = minutes["bar_open_source_wall_clock"].dt.strftime("%Y-%m")
    monthly = (
        minutes.groupby("month")
        .agg(minutes=("quote_complete", "size"), quote_complete=("quote_complete", "sum"))
        .reset_index()
    )
    monthly["share"] = monthly["quote_complete"] / monthly["minutes"]
    overall = minutes["quote_complete"].mean()
    monthly.to_csv(out / "tables" / "quote_completeness_by_month.csv", index=False)

    manifest = json.loads(COVERAGE_MANIFEST.read_text(encoding="utf-8"))
    expected = manifest["minutes_quote_complete"] / manifest["m1_rows"]
    if abs(overall - expected) > 1e-9:
        raise SystemExit(f"quote completeness {overall:.6f} does not match audit {expected:.6f}")

    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    labels = [pd.Period(m).strftime("%b %Y") for m in monthly["month"]]
    bars = ax.bar(range(len(monthly)), monthly["share"] * 100, color="#2a6fbb")
    for bar_, share in zip(bars, monthly["share"], strict=True):
        ax.text(
            bar_.get_x() + bar_.get_width() / 2,
            bar_.get_height() + 1,
            f"{share * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.axhline(overall * 100, color="#444444", linestyle="--", linewidth=0.9)
    ax.text(
        -0.4,
        97,
        f"Dashed line: all training minutes, {overall * 100:.2f}%",
        ha="left",
        fontsize=8,
        color="#444444",
    )
    ax.set_xticks(range(len(monthly)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Minutes with complete quotes (%)")
    fig.savefig(out / "figures" / "quote_completeness_by_month.png", dpi=160)
    plt.close(fig)
    return {"overall_share": overall, "months": len(monthly), "minutes": len(minutes)}


def export_identity(out: Path) -> dict[str, Any]:
    """Write the training-window file identity table from the raw data manifest."""
    identity = json.loads(IDENTITY_JSON.read_text(encoding="utf-8"))
    windows = identity["dataset_windows"]
    with (out / "tables" / "data_identity_windows.csv").open(
        "w", newline="", encoding="utf-8"
    ) as h:
        writer = csv.writer(h)
        writer.writerow(["role", "start_inclusive", "end_inclusive", "period_role"])
        for role, spec in windows.items():
            writer.writerow(
                [
                    role,
                    spec["start_inclusive"],
                    spec["end_inclusive"],
                    spec.get("period_role", "training window"),
                ]
            )
    with (out / "tables" / "data_identity_files.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.writer(h)
        writer.writerow(["path", "sha256"])
        for item in identity.get("files", []):
            writer.writerow([item["path"], item["sha256"]])
    return {"files": len(identity.get("files", [])), "source_sha256": file_sha256(IDENTITY_JSON)}


def main() -> int:
    """Export every training-window data artifact and write a provenance manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out = args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    quality = export_bar_quality(out)
    figures = export_m1_figures(out, quality["m1"])
    completeness = export_quote_completeness(out)
    identity = export_identity(out)

    first_date, last_date = get_training_window_config(load_config())
    outputs = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        "schema": "training-window data artifacts v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "training_window_source_clock": [f"{first_date} 00:00", f"{last_date} 23:59"],
        "producer": "scripts/research/analysis/market_data/export_training_data_artifacts.py",
        "producer_sha256": file_sha256(Path(__file__)),
        "inputs": {
            "bar_caches": quality["inputs"],
            "coverage_csv_sha256": file_sha256(COVERAGE_CSV),
            "coverage_manifest_sha256": file_sha256(COVERAGE_MANIFEST),
            "identity_json_sha256": identity["source_sha256"],
        },
        "quote_completeness": completeness,
        "figures": figures,
        "outputs": {str(p.relative_to(out)): file_sha256(p) for p in outputs},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(outputs)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
