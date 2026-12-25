from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa

from market_data import partitioned_bars
from market_data.event_schemas import FUTURES_BAR_SCHEMA
from market_data.futures.rollover import (
    FuturesFeatureIdentity,
    roll_opportunity_witness_set_sha256,
)
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.loading import load_verified_futures_minute_bars


def _master() -> InstrumentMaster:
    return InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="CME.ESZ6",
                venue="CME",
                root="ES",
                contract_code="ESZ6",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=50,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="fixture",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="synthetic-test-fixture",
            ),
        )
    )


def test_load_verified_futures_bars_converts_ticks_and_preserves_utc(
    tmp_path: Path,
) -> None:
    event_time = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
    table = pa.table(
        {
            "event_time": pa.array([event_time], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([None], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array(
                [event_time + timedelta(minutes=1)], type=pa.timestamp("ns", tz="UTC")
            ),
            "source_sequence": pa.array([None], type=pa.int64()),
            "source_flags": pa.array([None], type=pa.int32()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": [None],
            "schema_id": ["futures-bar-v1"],
            "open_ticks": pa.array([1], type=pa.int64()),
            "high_ticks": pa.array([2], type=pa.int64()),
            "low_ticks": pa.array([0], type=pa.int64()),
            "close_ticks": pa.array([1], type=pa.int64()),
            "volume": pa.array([3], type=pa.int64()),
        },
        schema=FUTURES_BAR_SCHEMA,
    )
    identity = FuturesFeatureIdentity(
        "a" * 64,
        "b" * 64,
        "fixture-v1",
        "c" * 64,
        "d" * 64,
        roll_opportunity_witness_set_sha256(()),
    )
    master = _master()
    published = partitioned_bars.publish_derived_futures_bar_dataset(
        table,
        tmp_path / "store",
        instrument_master=master,
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256="e" * 64,
        request_sha256="f" * 64,
        source_version="synthetic-fixture-v1",
        futures_feature_identity=identity,
        roll_opportunity_witnesses=(),
    )

    loaded = load_verified_futures_minute_bars(
        published.path,
        instrument_master=master,
        expected_manifest_sha256=published.identity,
        expected_futures_feature_identity=identity,
    )

    assert loaded.manifest_sha256 == published.identity
    assert loaded.futures_feature_identity == identity
    assert loaded.roll_opportunity_witnesses == ()
    assert str(loaded.bars.index.dtype) == "datetime64[ns, UTC]"
    assert loaded.available_at.at[event_time] == pd.Timestamp(event_time + timedelta(minutes=1))
    assert loaded.bars.iloc[0]["open"] == 0.25
    assert loaded.bars.iloc[0]["high"] == 0.5
    assert loaded.bars.at[event_time, "open_ticks"] == 1
    assert loaded.bars.at[event_time, "high_ticks"] == 2
    assert loaded.bars.at[event_time, "low_ticks"] == 0
    assert loaded.bars.at[event_time, "close_ticks"] == 1
    assert all(
        str(loaded.bars[column].dtype) == "int64"
        for column in ("open_ticks", "high_ticks", "low_ticks", "close_ticks")
    )
    assert loaded.bars.iloc[0]["volume"] == 3
