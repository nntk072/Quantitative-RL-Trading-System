from __future__ import annotations

import pandas as pd
import pytest

from market_data.transforms.align import align_timeframes, timeframe_close_times
from market_data.transforms.resample import build_all_timeframes, resample


def test_m10_resample_aggregates_ten_left_closed_m1_bars() -> None:
    index = pd.date_range("2025-01-01 00:00", periods=20, freq="min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "open": range(20),
            "high": [value + 2 for value in range(20)],
            "low": [value - 1 for value in range(20)],
            "close": [value + 1 for value in range(20)],
            "tickvol": [1] * 20,
            "vol": [2] * 20,
            "spread": [0.5] * 20,
        },
        index=index,
    )

    m10 = resample(m1, "M10")

    assert m10.index.equals(index[[0, 10]])
    assert m10.iloc[0].to_dict() == {
        "open": 0.0,
        "high": 11.0,
        "low": -1.0,
        "close": 10.0,
        "tickvol": 10.0,
        "vol": 20.0,
        "spread": 0.5,
    }
    assert m10.iloc[1]["open"] == 10
    assert m10.iloc[1]["close"] == 20


def test_build_all_timeframes_includes_m10() -> None:
    index = pd.date_range("2025-01-01", periods=20, freq="min", tz="UTC")
    m1 = pd.DataFrame({"open": range(20)}, index=index)

    frames = build_all_timeframes(m1)

    assert "M10" in frames
    assert len(frames["M10"]) == 2


def test_partial_resampled_bar_is_visible_only_at_close_and_first_later_m1() -> None:
    """Sparse source minutes remain partial and cannot leak into earlier M1 rows."""
    timezone = "Etc/GMT-3"
    index = pd.DatetimeIndex(
        [
            "2025-01-02 09:00",
            "2025-01-02 09:01",
            "2025-01-02 09:04",
            "2025-01-02 09:06",
            "2025-01-02 09:10",
        ],
        tz=timezone,
    )
    m1 = pd.DataFrame({"open": range(5), "close": [10, 11, 14, 16, 20]}, index=index)
    m5 = resample(m1, "M5")
    close_times = timeframe_close_times(m5, "M5")
    aligned = align_timeframes(m1, {"M5": m5}, availability_times={"M5": close_times})

    assert m5.loc[index[0], "close"] == 14
    assert pd.isna(aligned.loc[index[2], "M5_close"])
    assert aligned.loc[index[3], "M5_close"] == 14
    assert aligned.loc[index[4], "M5_close"] == 16


def test_resample_preserves_exact_integer_ohlc_ticks() -> None:
    index = pd.date_range("2025-01-01 00:00", periods=6, freq="min", tz="UTC")
    ticks = pd.DataFrame(
        {
            "open_ticks": [100, 101, 102, 103, 104, 105],
            "high_ticks": [101, 102, 103, 104, 105, 106],
            "low_ticks": [99, 100, 101, 102, 103, 104],
            "close_ticks": [101, 102, 103, 104, 105, 106],
        },
        index=index,
        dtype="int64",
    )
    bars = (
        ticks.rename(
            columns={
                "open_ticks": "open",
                "high_ticks": "high",
                "low_ticks": "low",
                "close_ticks": "close",
            }
        )
        * 0.25
    )
    m1 = pd.concat([bars, ticks], axis=1)

    m3 = resample(m1, "M3")

    assert m3.loc[index[0], "open_ticks"] == 100
    assert m3.loc[index[0], "high_ticks"] == 103
    assert m3.loc[index[0], "low_ticks"] == 99
    assert m3.loc[index[0], "close_ticks"] == 103
    assert all(m3[name].dtype.kind in "iu" for name in ticks.columns)


def test_resample_rejects_partial_or_float_ohlc_tick_metadata() -> None:
    index = pd.date_range("2025-01-01 00:00", periods=3, freq="min", tz="UTC")
    base = pd.DataFrame(
        {
            "open": [25.0, 25.25, 25.5],
            "high": [25.25, 25.5, 25.75],
            "low": [24.75, 25.0, 25.25],
            "close": [25.25, 25.5, 25.75],
        },
        index=index,
    )
    partial = base.assign(open_ticks=[100, 101, 102])
    with pytest.raises(ValueError, match="all four"):
        resample(partial, "M3")

    float_ticks = base.assign(
        open_ticks=[100.0, 101.0, 102.0],
        high_ticks=[101.0, 102.0, 103.0],
        low_ticks=[99.0, 100.0, 101.0],
        close_ticks=[101.0, 102.0, 103.0],
    )
    with pytest.raises(ValueError, match="exact integers"):
        resample(float_ticks, "M3")

    missing_ticks = base.assign(
        open_ticks=pd.Series([100, pd.NA, 102], index=index, dtype="Int64"),
        high_ticks=pd.Series([101, 102, 103], index=index, dtype="Int64"),
        low_ticks=pd.Series([99, 100, 101], index=index, dtype="Int64"),
        close_ticks=pd.Series([101, 102, 103], index=index, dtype="Int64"),
    )
    with pytest.raises(ValueError, match="exact integers"):
        resample(missing_ticks, "M3")

    overflow_ticks = base.assign(
        **{
            name: pd.Series([2**63] * len(index), index=index, dtype="uint64")
            for name in ("open_ticks", "high_ticks", "low_ticks", "close_ticks")
        }
    )
    with pytest.raises(ValueError, match="fit in int64"):
        resample(overflow_ticks, "M3")
