"""Contracts for pinned live-source calendars and bar availability."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.transforms.live_bar_calendar import expected_live_opens, live_source_contract


@pytest.fixture
def calendar_pin(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    calendar = {
        "schema": "live-bar-calendar-v1",
        "symbol": "BTCUSDT",
        "provider": "binance",
        "feed_id": "spot",
        "clock": "utc_open",
        "coverage_start": "2026-01-05T00:00:00Z",
        "coverage_end": "2026-01-06T00:00:00Z",
        "segments": [
            {
                "open": "2026-01-05T10:00:00Z",
                "close": "2026-01-05T10:12:00Z",
                "anchors": {"M5": "2026-01-05T10:00:00Z"},
            },
            {
                "open": "2026-01-05T11:00:00Z",
                "close": "2026-01-05T11:10:00Z",
                "anchors": {"M5": "2026-01-05T11:00:00Z"},
            },
        ],
    }
    path = tmp_path / "calendar.json"
    payload = json.dumps(calendar).encode()
    path.write_bytes(payload)
    pin = {
        "provider": "binance",
        "feed_id": "spot",
        "clock": "utc_open",
        "calendar_path": path.name,
        "calendar_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return pin, calendar


def _save_calendar(root: Path, pin: dict[str, Any], calendar: dict[str, Any]) -> None:
    payload = json.dumps(calendar).encode()
    (root / pin["calendar_path"]).write_bytes(payload)
    pin["calendar_sha256"] = hashlib.sha256(payload).hexdigest()


def _config(pin: dict[str, Any]) -> Any:
    return OmegaConf.create(
        {
            "features": {"live_source": pin},
            "data": {"primary": "BTCUSDT", "tz": "UTC"},
            "session": {},
        }
    )


def test_calendar_requires_complete_authenticated_identity(
    calendar_pin: Any, tmp_path: Path
) -> None:
    pin, calendar = calendar_pin
    assert live_source_contract(_config({}), tmp_path) is None
    with pytest.raises(ValueError, match="not approved"):
        live_source_contract(_config({}), tmp_path, require_live=True)
    with pytest.raises(ValueError, match="complete live source"):
        live_source_contract(_config({"provider": "binance"}), tmp_path)
    assert live_source_contract(_config(pin), tmp_path, require_live=True) == {
        "symbol": "BTCUSDT",
        "provider": "binance",
        "feed_id": "spot",
        "clock": "utc_open",
        "calendar_sha256": pin["calendar_sha256"],
    }
    pin["calendar_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity differs"):
        live_source_contract(_config(pin), tmp_path)
    _save_calendar(tmp_path, pin, calendar)
    calendar["symbol"] = "ETHUSDT"
    _save_calendar(tmp_path, pin, calendar)
    with pytest.raises(ValueError, match="identity differs"):
        live_source_contract(_config(pin), tmp_path)


def test_calendar_rejects_gaps_in_coverage_and_invalid_segments(
    calendar_pin: Any, tmp_path: Path
) -> None:
    pin, calendar = calendar_pin
    with pytest.raises(ValueError, match="coverage"):
        live_source_contract(_config(pin), tmp_path, first=pd.Timestamp("2026-01-04T23:59:00Z"))
    calendar["segments"][1]["open"] = "2026-01-05T10:05:00Z"
    _save_calendar(tmp_path, pin, calendar)
    with pytest.raises(ValueError, match="segments are invalid"):
        live_source_contract(_config(pin), tmp_path)
    calendar["segments"][1]["open"] = "2026-01-05T11:00:00Z"
    calendar["segments"][1]["anchors"] = {"BAD": "2026-01-05T11:00:00Z"}
    _save_calendar(tmp_path, pin, calendar)
    with pytest.raises(ValueError, match="unsupported"):
        live_source_contract(_config(pin), tmp_path)
    calendar["segments"][1]["anchors"] = {"M5": "2026-01-05T11:00:00"}
    _save_calendar(tmp_path, pin, calendar)
    with pytest.raises(ValueError, match="timezone-aware"):
        live_source_contract(_config(pin), tmp_path)


def test_expected_opens_excludes_breaks_unfinished_and_partial_bars(
    calendar_pin: Any, tmp_path: Path
) -> None:
    pin, _ = calendar_pin
    kwargs = {
        "symbol": "BTCUSDT",
        "timeframe": "M5",
        "first": pd.Timestamp("2026-01-05T10:00:00Z"),
        "cutoff": pd.Timestamp("2026-01-05T11:07:00Z"),
        "config": _config(pin),
        "root": tmp_path,
    }
    actual = expected_live_opens(pin, **kwargs)
    assert list(actual) == list(
        pd.to_datetime(
            ["2026-01-05T10:00:00Z", "2026-01-05T10:05:00Z", "2026-01-05T11:00:00Z"], utc=True
        )
    )
    kwargs["cutoff"] = pd.Timestamp("2026-01-05T11:10:00Z")
    actual = expected_live_opens(pin, **kwargs)
    assert list(actual[-2:]) == list(
        pd.to_datetime(["2026-01-05T11:00:00Z", "2026-01-05T11:05:00Z"], utc=True)
    )
    kwargs["first"] = pd.Timestamp("2026-01-05T10:30:00Z")
    kwargs["cutoff"] = pd.Timestamp("2026-01-05T10:45:00Z")
    assert expected_live_opens(pin, **kwargs).empty
    kwargs["timeframe"] = "M2"
    with pytest.raises(ValueError, match="unsupported"):
        expected_live_opens(pin, **kwargs)


def test_calendar_file_and_timezone_are_required(calendar_pin: Any, tmp_path: Path) -> None:
    pin, _ = calendar_pin
    pin["calendar_path"] = "missing.json"
    with pytest.raises(ValueError, match="missing or too large"):
        live_source_contract(_config(pin), tmp_path)
    pin["calendar_path"] = "calendar.json"
    with pytest.raises(ValueError, match="timezone-aware"):
        live_source_contract(_config(pin), tmp_path, cutoff=pd.Timestamp("2026-01-05"))


def test_scheduled_close_accepts_only_a_confirmed_short_final_bar(
    calendar_pin: Any, tmp_path: Path
) -> None:
    pin, calendar = calendar_pin
    calendar["segments"] = [
        {
            "open": "2026-01-05T17:00:00Z",
            "close": "2026-01-05T17:12:00Z",
            "anchors": {"M5": "2026-01-05T17:00:00Z"},
        }
    ]
    _save_calendar(tmp_path, pin, calendar)
    config = _config(pin)
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("session_date,scheduled_ny_close_broker_time\n2026-01-05,17:12\n")
    config.data.session_schedule_file = str(schedule)
    opens = expected_live_opens(
        pin,
        symbol="BTCUSDT",
        timeframe="M5",
        first=pd.Timestamp("2026-01-05T17:00:00Z"),
        cutoff=pd.Timestamp("2026-01-05T17:12:00Z"),
        config=config,
        root=tmp_path,
    )
    assert list(opens) == list(
        pd.to_datetime(
            ["2026-01-05T17:00:00Z", "2026-01-05T17:05:00Z", "2026-01-05T17:10:00Z"],
            utc=True,
        )
    )
    config.session.start = "18:00"
    regular = expected_live_opens(
        pin,
        symbol="BTCUSDT",
        timeframe="M5",
        first=pd.Timestamp("2026-01-05T17:00:00Z"),
        cutoff=pd.Timestamp("2026-01-05T17:12:00Z"),
        config=config,
        root=tmp_path,
    )
    assert len(regular) == 2


def test_expected_opens_requires_a_covered_grid(calendar_pin: Any, tmp_path: Path) -> None:
    pin, calendar = calendar_pin
    calendar["segments"][0]["anchors"] = {"M1": "2026-01-05T10:00:00Z"}
    _save_calendar(tmp_path, pin, calendar)
    kwargs = {
        "symbol": "BTCUSDT",
        "timeframe": "M5",
        "first": pd.Timestamp("2026-01-05T10:00:00Z"),
        "cutoff": pd.Timestamp("2026-01-05T10:10:00Z"),
        "config": _config(pin),
        "root": tmp_path,
    }
    with pytest.raises(ValueError, match="no timeframe grid"):
        expected_live_opens(pin, **kwargs)
    kwargs["cutoff"] = pd.Timestamp("2026-01-06T00:01:00Z")
    with pytest.raises(ValueError, match="coverage"):
        expected_live_opens(pin, **kwargs)
