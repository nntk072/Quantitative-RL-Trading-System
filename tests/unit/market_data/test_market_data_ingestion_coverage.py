"""Cache identity of an M1-derived timeframe in market_data.loading.market_data_ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.loading import market_data_ingestion


class _StopAfterIdentity(Exception):
    """Raised by the identity stub so the pipeline stops once the derived identity is observed."""


def test_derived_timeframe_identity_is_bound_to_the_m1_source_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "cache_dir": str(tmp_path / "cache"),
                "raw_dir": str(tmp_path / "bars"),
                "m1_files": {"US100.cash": "US100_M1.csv"},
                "tz": "UTC",
                "timestamp_clock": "native",
                "bar_timestamp_convention": "open",
                "symbols": ["US100.cash"],
                "timeframes": ["M5"],
            },
            "session": {"tz": "UTC", "end": "23:00"},
        }
    )
    bars = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.DatetimeIndex(["2026-01-02 10:00"], tz="UTC", name="datetime"),
    )
    observed: dict[str, Any] = {}

    def record_identity(**kwargs: Any) -> str:
        observed.update(kwargs)
        raise _StopAfterIdentity

    monkeypatch.setattr(
        market_data_ingestion, "_preflight_bar_sources", lambda specs, *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        market_data_ingestion,
        "_load_stable_bars",
        lambda path, **_kwargs: (bars.copy(), "source-hash"),
    )
    monkeypatch.setattr(
        market_data_ingestion, "quantize_bar_prices", lambda bars_in, _grid: bars_in
    )
    monkeypatch.setattr(market_data_ingestion, "clean", lambda bars_in, **_kwargs: bars_in)
    monkeypatch.setattr(
        market_data_ingestion, "add_session_labels", lambda bars_in, **_kwargs: bars_in
    )
    monkeypatch.setattr(market_data_ingestion, "add_session_id", lambda bars_in, **_kwargs: bars_in)
    monkeypatch.setattr(market_data_ingestion, "build_bar_cache_identity", record_identity)

    with pytest.raises(_StopAfterIdentity):
        market_data_ingestion.run_pipeline(cfg)

    source_identity = str(observed["source_identity"])
    assert source_identity.startswith("derived-from-M1:source-hash:M5")
    assert observed["timeframe"] == "M5"
