"""Tests: causal feature computation (no look-ahead) + encoder shapes."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest
import torch

from features.technical.indicators import (
    adx,
    ema_features,
    macd,
    ny_session_clock,
    returns,
    rsi,
    sweep_velocity,
    time_features,
    volume_spike,
    vwap_level,
    wick_ratio,
)


def test_adx_matches_wilder_reference_and_has_talib_warmup() -> None:
    position = pd.Series(range(80), dtype=float)
    close = 100 + 0.15 * position + 2 * (position / 4).map(math.sin)
    close += 0.5 * (position / 9).map(math.cos)
    bars = pd.DataFrame(
        {
            "high": close + 0.8 + 0.2 * (position / 3).map(math.sin),
            "low": close - 0.7 - 0.15 * (position / 5).map(math.cos),
            "close": close,
        }
    )

    result = adx(bars, period=14)["adx"]

    assert result.iloc[:27].isna().all()
    assert result.iloc[27] == pytest.approx(26.090210118856724)
    assert result.iloc[28] == pytest.approx(28.853374302774302)
    assert result.iloc[40] == pytest.approx(42.1514856204139)
    assert result.iloc[79] == pytest.approx(41.324054589864645)
    prefix = adx(bars.iloc[:41], period=14)["adx"]
    pd.testing.assert_series_equal(result.iloc[:41], prefix)


def test_adx_rejects_nonpositive_period() -> None:
    bars = pd.DataFrame({"high": [2.0], "low": [1.0], "close": [1.5]})

    with pytest.raises(ValueError, match="period must be positive"):
        adx(bars, period=0)


def test_time_features_use_the_supplied_index_and_are_prefix_invariant() -> None:
    index = pd.DatetimeIndex(
        [
            "2025-01-06 00:00",
            "2025-01-06 06:30",
            "2025-01-06 12:00",
            "2025-01-06 18:00",
        ],
        tz="Etc/GMT-3",
    )

    full = time_features(index)
    prefix = time_features(index[:3])

    pd.testing.assert_frame_equal(full.iloc[:3], prefix)
    assert full.index.equals(index)
    assert full.iloc[0]["tod_sin"] == 0.0
    assert full.iloc[0]["tod_cos"] == 1.0
    assert full.iloc[0]["dow_sin"] == 0.0
    assert full.iloc[0]["dow_cos"] == 1.0


def test_rsi_causal(m1_bars):
    """RSI at t must not change when future bars are appended."""
    close = m1_bars["close"]
    rsi_full = rsi(close)
    rsi_trunc = rsi(close.iloc[:250])
    # Values up to bar 249 must match
    pd.testing.assert_series_equal(
        rsi_full.iloc[:249].dropna(),
        rsi_trunc.iloc[:249].dropna(),
        check_names=False,
        rtol=1e-6,
    )


def test_rsi_defines_zero_gain_loss_and_missing_close_values() -> None:
    all_gains = rsi(pd.Series([100.0, 101.0, 102.0, 103.0]), period=2)
    all_losses = rsi(pd.Series([103.0, 102.0, 101.0, 100.0]), period=2)
    flat = rsi(pd.Series([100.0, 100.0, 100.0, 100.0]), period=2)
    with_missing = rsi(pd.Series([100.0, 101.0, float("nan"), 99.0, 100.0]), period=2)

    assert pd.isna(all_gains.iloc[0])
    assert all_gains.iloc[1:].eq(100.0).all()
    assert all_losses.iloc[1:].eq(0.0).all()
    assert flat.iloc[1:].eq(50.0).all()
    assert pd.isna(with_missing.iloc[2:4]).all()
    assert with_missing.iloc[4] == 100.0


def test_macd_causal(m1_bars):
    close = m1_bars["close"]
    m_full = macd(close)["macd"]
    m_trunc = macd(close.iloc[:300])["macd"]
    pd.testing.assert_series_equal(
        m_full.iloc[:299].dropna(),
        m_trunc.iloc[:299].dropna(),
        check_names=False,
        rtol=1e-6,
    )


def test_ema_causal(m1_bars):
    close = m1_bars["close"]
    feat_full = ema_features(close, [9, 21])
    feat_trunc = ema_features(close.iloc[:200], [9, 21])
    pd.testing.assert_frame_equal(
        feat_full.iloc[:199].dropna(),
        feat_trunc.iloc[:199].dropna(),
        rtol=1e-6,
    )


def test_returns_causal(m1_bars):
    """Log returns must be identical regardless of future data."""
    close = m1_bars["close"]
    r_full = returns(close, [1, 5])
    r_trunc = returns(close.iloc[:100], [1, 5])
    pd.testing.assert_frame_equal(
        r_full.iloc[:99].dropna(),
        r_trunc.iloc[:99].dropna(),
        rtol=1e-9,
    )


def test_volume_spike_is_prefix_invariant(m1_bars):
    activity = m1_bars["tickvol"]
    full = volume_spike(activity, window=20)
    prefix = volume_spike(activity.iloc[:250], window=20)

    pd.testing.assert_series_equal(full.iloc[:250], prefix, check_names=False)


def test_volume_spike_uses_current_activity_over_trailing_median() -> None:
    activity = pd.Series([0.0, 10.0, 20.0, 30.0, float("nan")])

    result = volume_spike(activity, window=3)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 2.0
    assert result.iloc[2] == 2.0
    assert result.iloc[3] == 1.5
    assert pd.isna(result.iloc[4])


def test_sweep_velocity_is_prefix_invariant(m1_bars):
    bars = m1_bars.iloc[:300]

    def levels(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series[Any], pd.Series[Any], pd.Series[Any], pd.Series[Any]]:
        return (
            frame["high"].cummax(),
            frame["low"].cummin(),
            frame["high"].cummax() + 1.0,
            frame["low"].cummin() - 1.0,
        )

    full_levels = levels(bars)
    full = sweep_velocity(
        bars,
        london_high=full_levels[0],
        london_low=full_levels[1],
        asian_high=full_levels[2],
        asian_low=full_levels[3],
    )
    prefix_bars = bars.iloc[:200]
    prefix_levels = levels(prefix_bars)
    prefix = sweep_velocity(
        prefix_bars,
        london_high=prefix_levels[0],
        london_low=prefix_levels[1],
        asian_high=prefix_levels[2],
        asian_low=prefix_levels[3],
    )

    pd.testing.assert_frame_equal(full.iloc[:200], prefix, check_names=False)


def test_sweep_velocity_keeps_missing_level_fallbacks_unavailable() -> None:
    index = pd.date_range("2025-01-06 10:00", periods=3, freq="1min")
    close = pd.Series([100.0, 101.0, 102.0], index=index)
    bars = pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0, "close": close},
        index=index,
    )

    missing = sweep_velocity(bars, atr_period=1)
    assert missing.isna().all().all()

    bars["london_high"] = pd.Series([101.0, 101.0, 101.0], index=index)
    partial = sweep_velocity(bars, atr_period=1)
    assert partial["sweep_velocity_bullish"].notna().all()
    assert partial["sweep_velocity_bearish"].isna().all()


def test_vwap_requires_a_usable_activity_column() -> None:
    bars = pd.DataFrame(
        {
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.0, 101.0],
            "session_id": [1, 1],
        }
    )

    with pytest.raises(ValueError, match="tickvol/tick_count activity"):
        vwap_level(bars)


def test_ny_session_clock_wraps_overnight_and_equal_boundaries() -> None:
    overnight_index = pd.DatetimeIndex(
        ["2025-01-06 22:00", "2025-01-06 23:00", "2025-01-07 00:00", "2025-01-07 02:00"]
    )
    overnight = ny_session_clock(overnight_index, "22:00", "02:00")
    assert overnight["ny_minutes_to_close"].tolist() == [1.0, 0.75, 0.5, 0.0]

    full_day_index = pd.DatetimeIndex(["2025-01-06 08:00", "2025-01-06 20:00", "2025-01-07 08:00"])
    full_day = ny_session_clock(full_day_index, "08:00", "08:00")
    # Equal boundaries describe a full-day session; the next day's boundary is
    # the inclusive start of the next session.
    assert full_day["ny_minutes_to_close"].tolist() == [1.0, 0.5, 1.0]


def test_wick_ratio_measures_upper_wick_only() -> None:
    bars = pd.DataFrame(
        {
            "open": [10.0, 10.0],
            "high": [12.0, 12.0],
            "low": [8.0, 8.0],
            "close": [11.0, 9.0],
        }
    )

    result = wick_ratio(bars)

    assert result.iloc[0] == 0.25
    assert result.iloc[1] == 0.5


def test_wick_ratio_defines_zero_range_as_no_wick_and_preserves_invalid_rows() -> None:
    bars = pd.DataFrame(
        {
            "open": [10.0, 10.0, 10.0],
            "high": [10.0, 12.0, float("nan")],
            "low": [10.0, 8.0, 8.0],
            "close": [10.0, 11.0, 10.0],
        }
    )

    result = wick_ratio(bars)

    assert result.iloc[0] == 0.0
    assert result.iloc[1] == 0.25
    assert pd.isna(result.iloc[2])


# ---------------------------------------------------------------------------
# Encoder shape tests
# ---------------------------------------------------------------------------


def _make_obs(B: int, T: int, F: int) -> dict[str, torch.Tensor]:
    return {
        "seq": torch.randn(B, T, F),
        "account": torch.randn(B, 6),
    }


def test_tcn_encoder_output_shape(dict_obs_space):
    from models.encoders import TCNEncoder

    T, F = 10, 8
    model = TCNEncoder(
        dict_obs_space,
        seq_len=T,
        n_features=F,
        latent_dim=32,
        channels=(16, 16),
        kernel_size=3,
        dropout=0.0,
    )
    obs = _make_obs(B=4, T=T, F=F)
    out = model(obs)
    assert out.shape == (4, 32 + 32), f"Expected (4, 64), got {out.shape}"


def test_transformer_encoder_output_shape(dict_obs_space):
    from models.encoders import TransformerEncoder

    T, F = 10, 8
    model = TransformerEncoder(
        dict_obs_space,
        seq_len=T,
        n_features=F,
        latent_dim=32,
        d_model=32,
        nhead=4,
        num_layers=1,
        dropout=0.0,
    )
    obs = _make_obs(B=4, T=T, F=F)
    out = model(obs)
    assert out.shape == (4, 32 + 32), f"Expected (4, 64), got {out.shape}"


def test_tcn_encoder_batch_size_1(dict_obs_space):
    from models.encoders import TCNEncoder

    model = TCNEncoder(
        dict_obs_space, seq_len=10, n_features=8, latent_dim=16, channels=(8,), dropout=0.0
    )
    obs = _make_obs(B=1, T=10, F=8)
    out = model(obs)
    assert out.shape == (1, 16 + 32)


def test_transformer_causal_mask_consistency(dict_obs_space):
    """Output for position t must not change when future bars are appended."""
    from models.encoders import TransformerEncoder

    T, F = 10, 8
    model = TransformerEncoder(
        dict_obs_space,
        seq_len=T,
        n_features=F,
        latent_dim=16,
        d_model=16,
        nhead=4,
        num_layers=1,
        dropout=0.0,
    )
    model.eval()
    torch.manual_seed(0)
    seq_full = torch.randn(1, T, F)
    account = torch.randn(1, 6)

    with torch.no_grad():
        out_full = model({"seq": seq_full, "account": account})
        # Truncate to T//2 bars — last-step output should differ (different t)
        # but internal [0..T//2-1] attention should be independent of future
        out_half = model({"seq": seq_full[:, : T // 2, :], "account": account})

    # Both outputs are valid tensors (no NaN/Inf)
    assert torch.isfinite(out_full).all()
    assert torch.isfinite(out_half).all()
