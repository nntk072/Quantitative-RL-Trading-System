"""Value-level parity contract: raw MT5 export rows vs published quote Parquet (plan B4, B5).

The comparison scripts under ``planning/native_modernization/data_schemas`` define the rule: rows are compared
exactly on time (ms), bid, ask and source flags, NaN equals NaN, and a row that cannot be localized is counted,
never dropped. These tests pin that rule on small synthetic exports so the evidence JSON stays reproducible.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from planning.native_modernization.data_schemas import value_parity_day as day_mod
from planning.native_modernization.data_schemas import value_parity_full as full_mod

HEADER = "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>\n"
HELSINKI = ZoneInfo("Europe/Helsinki")


def _write_export(path: Path, rows: list[tuple[str, str, str, str, str]]) -> Path:
    """Write an MT5 tick export: ``(date, time, bid, ask, flags)`` per row."""
    lines = [HEADER] + [f"{d}\t{t}\t{b}\t{a}\t\t0\t{f}\n" for d, t, b, a, f in rows]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write_parts(parts: Path, rows: list[tuple[int, float, float, int]]) -> None:
    """Write published quote rows ``(utc_ms, bid, ask, source_flags)`` as one Parquet part."""
    parts.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "event_time": pa.array([r[0] * 1_000_000 for r in rows], type=pa.int64()).cast(
                pa.timestamp("ns", tz="UTC")
            ),
            "bid": pa.array([r[1] for r in rows], type=pa.float64()),
            "ask": pa.array([r[2] for r in rows], type=pa.float64()),
            "source_flags": pa.array([r[3] for r in rows], type=pa.int64()),
            "source_sequence": pa.array(range(len(rows)), type=pa.int64()),
        }
    )
    pq.write_table(table, parts / "quotes_part_0000.parquet")


def _helsinki_ms(local: str) -> int:
    """UTC epoch milliseconds for a Helsinki-local ISO time, independent of the host timezone."""
    aware = dt.datetime.fromisoformat(local).replace(tzinfo=HELSINKI)
    return int(aware.astimezone(dt.UTC).timestamp()) * 1000


def test_day_utc_ms_uses_helsinki_offset() -> None:
    # 2025.06.02 is summer time (UTC+3): 10:00:00.250 local is 07:00:00.250 UTC.
    assert (
        day_mod._utc_ms("2025.06.02", "10:00:00.250") == _helsinki_ms("2025-06-02T10:00:00") + 250
    )


def test_same_treats_nan_as_equal_and_none_as_distinct() -> None:
    assert day_mod._same(float("nan"), float("nan"))
    assert day_mod._same(None, None)
    assert not day_mod._same(None, 1.0)
    assert not day_mod._same(1.0, 1.0000001)


def test_day_comparison_matches_and_excludes_other_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_export(
        tmp_path / "export.tsv",
        [
            ("2025.06.02", "10:00:00.000", "1.10000", "1.10010", "0"),
            ("2025.06.02", "10:00:01.000", "1.10002", "1.10012", "4"),
            ("2025.06.03", "10:00:00.000", "9.99999", "9.99999", "0"),  # other day, must not count
        ],
    )
    parts = tmp_path / "parts"
    _write_parts(
        parts,
        [
            (_helsinki_ms("2025-06-02T10:00:00"), 1.10000, 1.10010, 0),
            (_helsinki_ms("2025-06-02T10:00:01"), 1.10002, 1.10012, 4),
        ],
    )
    out = tmp_path / "day.json"
    code = _run(
        monkeypatch,
        day_mod,
        ["--day", "2025.06.02", "--source", str(source), "--parts", str(parts), "--out", str(out)],
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert doc["all_values_equal"] is True
    assert doc["source_rows"] == doc["published_rows"] == 2


def test_day_comparison_counts_a_bid_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_export(
        tmp_path / "export.tsv", [("2025.06.02", "10:00:00.000", "1.10000", "1.10010", "0")]
    )
    parts = tmp_path / "parts"
    _write_parts(parts, [(_helsinki_ms("2025-06-02T10:00:00"), 1.10001, 1.10010, 0)])
    out = tmp_path / "day.json"
    code = _run(
        monkeypatch,
        day_mod,
        ["--day", "2025.06.02", "--source", str(source), "--parts", str(parts), "--out", str(out)],
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert doc["bid_mismatches"] == 1
    assert doc["all_values_equal"] is False


def test_full_window_counts_unlocalized_rows_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2025-03-30 03:30 Helsinki does not exist (spring-forward gap): it must be counted, not dropped.
    source = _write_export(
        tmp_path / "export.tsv",
        [
            ("2025.03.30", "03:30:00.000", "1.10000", "1.10010", "0"),
            ("2025.06.02", "10:00:00.000", "1.10000", "1.10010", "0"),
        ],
    )
    parts = tmp_path / "parts"
    _write_parts(parts, [(_helsinki_ms("2025-06-02T10:00:00"), 1.10000, 1.10010, 0)])
    out = tmp_path / "full.json"
    code = _run(
        monkeypatch, full_mod, ["--source", str(source), "--parts", str(parts), "--out", str(out)]
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert doc["source_unlocalized"] == 1
    assert doc["source_rows_before_cutoff"] == 2
    assert doc["all_values_equal"] is False


@pytest.mark.parametrize("bad_day", ["2025-06-02", "not-a-day"])
def test_day_utc_ms_rejects_non_dotted_dates(bad_day: str) -> None:
    with pytest.raises(ValueError):
        day_mod._utc_ms(bad_day, "10:00:00.000")


def _run(monkeypatch: pytest.MonkeyPatch, module: ModuleType, args: list[str]) -> int:
    """Run a parity script's ``main`` with the given command-line arguments."""
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    return int(module.main())
