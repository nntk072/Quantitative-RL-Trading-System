"""Bundle key and source-array construction tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from market_data.transforms.sessions import session_reference_index
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)


def test_bundle_key_separates_different_input_slices(tmp_path: Path) -> None:
    """A shorter evaluation prefix cannot reuse the full training bundle."""
    from simulation.environment.bundles import build_env_bundle
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    features = _make_features(bars)
    config = OmegaConf.create(
        {"env": {"strategy_actions": False, "obs_window": 10}, "data": {"raw_dir": str(tmp_path)}}
    )
    full = build_env_bundle(
        tmp_path,
        bars,
        features,
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="slice-key-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    prefix = build_env_bundle(
        tmp_path,
        bars.iloc[:32],
        features.iloc[:32],
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="slice-key-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    assert full != prefix


def test_bundle_key_separates_changed_tick_quotes(tmp_path: Path) -> None:
    """Quotes scaled after loading cannot reuse the bundle of the recorded quotes."""
    from market_data.loading.ticks import TickBook
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.shared_bundle import load_bundle
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    features = _make_features(bars)
    config = OmegaConf.create(
        {"env": {"strategy_actions": False, "obs_window": 10}, "data": {"raw_dir": str(tmp_path)}}
    )
    ticks = pd.DatetimeIndex(bars.index).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    bid = np.full(len(ticks), 100.0, dtype=np.float32)
    book = TickBook(ticks, bid, bid + 1.0)
    paths = [
        build_env_bundle(
            tmp_path,
            bars,
            features,
            config,
            raw_columns=BaselineStrategy().raw_columns,
            feature_config_hash="tick-key-v1",
            tickbook=quotes,
            pre_ny_by_date=None,
        )
        for quotes in (book, book.with_spread_multiplier(2.0))
    ]

    assert paths[0] != paths[1]
    assert load_bundle(paths[1]).arrays["tick_ask"][0] == 102.0


def test_bundle_materializes_and_keys_the_exact_observation_allowlist(tmp_path: Path) -> None:
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.shared_bundle import load_bundle
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    features = _make_features(bars)
    features["ema_21_dist"] = np.linspace(-0.01, 0.01, len(bars))
    features["M15_rsi"] = np.linspace(0.0, 100.0, len(bars))
    features["tick_spread_atr"] = 0.25
    config = OmegaConf.create(
        {
            "env": {
                "strategy_actions": False,
                "obs_window": 10,
                "observation_feature_allowlist": ["ema_21_dist"],
            },
            "data": {"raw_dir": str(tmp_path)},
        }
    )
    first_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="allowlist-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    config.env.observation_feature_allowlist = ["ema_21_dist", "M15_rsi"]
    second_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="allowlist-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )

    first = load_bundle(first_path)
    second = load_bundle(second_path)
    assert first_path != second_path
    assert first.manifest["config"]["env"]["observation_feature_allowlist"] == ["ema_21_dist"]
    assert first.manifest["column_names"]["obs_features"] == ["ema_21_dist", "reachable_r"]
    assert second.manifest["column_names"]["obs_features"] == [
        "ema_21_dist",
        "M15_rsi",
        "reachable_r",
    ]


def test_bundle_source_identity_hashes_native_timeframe_files(tmp_path: Path) -> None:
    from simulation.environment.bundles import _bundle_source_fingerprints

    training = tmp_path / "training"
    testing = tmp_path / "testing"
    training.mkdir()
    testing.mkdir()
    train_file = training / "US100_M3.csv"
    test_file = testing / "US100_M3.csv"
    train_file.write_bytes(b"train native M3 bars")
    test_file.write_bytes(b"test native M3 bars")
    cfg = OmegaConf.create(
        {
            "data": {
                "datasets": {
                    "training": {
                        "raw_dir": str(training),
                        "timeframe_files": {"M3": {"US100": train_file.name}},
                    },
                    "testing": {
                        "raw_dir": str(testing),
                        "timeframe_files": {"M3": {"US100": test_file.name}},
                    },
                }
            }
        }
    )

    first = _bundle_source_fingerprints(cfg)
    before = {record["sha256"] for record in first.values()}
    assert len(before) == 2

    train_file.write_bytes(b"changed train native M3 bars")
    second = _bundle_source_fingerprints(cfg)
    after = {record["sha256"] for record in second.values()}

    assert before != after


def test_bundle_preserves_exact_bar_ohlc_ticks_and_legacy_frames(tmp_path: Path) -> None:
    import pytest

    from simulation.environment.bundles import _bar_tick_arrays

    bars = _make_deterministic_bars(n=4)
    exact = np.array([[80001, 80002, 80000, 80001]] * len(bars), dtype=np.int64)
    bars[["open", "high", "low", "close"]] = exact * 0.25
    bars[["open_ticks", "high_ticks", "low_ticks", "close_ticks"]] = exact

    result = _bar_tick_arrays(bars)
    np.testing.assert_array_equal(result["bar_ohlc_ticks"], exact)
    assert _bar_tick_arrays(_make_deterministic_bars(n=4)) == {}

    partial = bars.drop(columns="close_ticks")
    with pytest.raises(ValueError, match="all four"):
        _bar_tick_arrays(partial)


def test_bundled_observation_matrix_matches_frames_path(tmp_path: Path) -> None:
    """The bundle observation matrix is byte-identical to the frame conversion."""
    from configuration import load_config
    from features import attach_reachable_r, select_obs_columns
    from market_data.loading.ticks import TickBook
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.shared_bundle import load_bundle
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    bars[["open_ticks", "high_ticks", "low_ticks", "close_ticks"]] = np.tile(
        np.array([80001, 80002, 80000, 80001], dtype=np.int64), (len(bars), 1)
    )
    bars[["open", "high", "low", "close"]] = (
        bars[["open_ticks", "high_ticks", "low_ticks", "close_ticks"]] * 0.25
    )
    bars["session"] = np.where(np.arange(len(bars)) % 2, "ny", "off")
    features = _make_features(bars)
    features["atr_5"] = ["invalid" if index == 0 else str(index + 1) for index in range(len(bars))]
    features["ema_21"] = np.linspace(19900.0, 20100.0, len(bars))
    tick_ts = bars.index.to_numpy(dtype="datetime64[ns]").view(np.int64).copy()
    tick_bid = np.linspace(20000.0, 20001.0, len(bars), dtype=np.float32)
    tick_ask = tick_bid + np.float32(0.5)
    tickbook = TickBook(tick_ts, tick_bid, tick_ask)
    pre_ny = {bars.index[0].date(): np.arange(6, dtype=np.float32).reshape(3, 2)}
    cfg = load_config()
    cfg.env.strategy_actions = False
    raw_columns: list[str] = list(BaselineStrategy().raw_columns)
    expected_frame = attach_reachable_r(select_obs_columns(features, raw_columns), bars, features)
    expected = np.ascontiguousarray(expected_frame.to_numpy(dtype=np.float32))
    bundle_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        cfg,
        raw_columns=raw_columns,
        feature_config_hash="fixture-v1",
        tickbook=tickbook,
        pre_ny_by_date=pre_ny,
    )
    bundle = load_bundle(bundle_path)
    actual = bundle["obs_features"]

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(
        bundle["bar_ohlc"], bars[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    )
    np.testing.assert_array_equal(
        bundle["bar_ohlc_ticks"], bars[["open_ticks", "high_ticks", "low_ticks", "close_ticks"]]
    )
    np.testing.assert_array_equal(bundle["bar_spread"], bars["spread"].to_numpy(dtype=np.float64))
    source_clock_model = str(cfg.data.get("timestamp_clock", "native"))
    expected_bar_index = session_reference_index(pd.DatetimeIndex(bars.index), source_clock_model)
    expected_bar_time_ns = (
        expected_bar_index.tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
        .view(np.int64)
    )
    np.testing.assert_array_equal(bundle["bar_time_ns"], expected_bar_time_ns)
    np.testing.assert_array_equal(bundle["bar_session_id"], bars["session_id"].to_numpy())
    np.testing.assert_array_equal(bundle["bar_session"], (np.arange(len(bars)) + 1) % 2)
    np.testing.assert_array_equal(
        bundle["bar_day_ord"],
        [day.toordinal() for day in expected_bar_index.date],
    )
    np.testing.assert_array_equal(
        bundle["atr_5"], pd.to_numeric(features["atr_5"], errors="coerce")
    )
    np.testing.assert_array_equal(bundle["ema_21"], features["ema_21"])
    np.testing.assert_array_equal(bundle["tick_ts"], tick_ts)
    np.testing.assert_array_equal(bundle["tick_bid"], tick_bid)
    np.testing.assert_array_equal(bundle["tick_ask"], tick_ask)
    np.testing.assert_array_equal(bundle["pre_ny_seq"][0], next(iter(pre_ny.values())))
    assert bundle.manifest["labels"]["session"] == ["ny", "off"]


def test_observation_allowlist_rejects_candidate_columns_removed_by_action_mode() -> None:
    import pytest

    from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
    from simulation.environment.bundles import observation_features
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    features = _make_features(bars)
    candidate_column = trade_setup_candidate_feature_columns()[0][1]
    features[candidate_column] = 1.0

    with pytest.raises(
        ValueError, match="allowlist conflicts with trade setup candidate exclusion"
    ):
        observation_features(
            bars,
            features,
            BaselineStrategy().raw_columns,
            observation_feature_allowlist=(candidate_column,),
            exclude_trade_setup_candidates=True,
        )


def test_explicit_observation_features_ignore_excluded_context_for_reachability() -> None:
    from simulation.environment.bundles import observation_features

    bars = _make_deterministic_bars(n=2_000)
    features = _make_features(bars)
    features["atr_5"] = 1.0
    features["po3_manipulation_low"] = bars["close"] - 100.0
    features["po3_manipulation_high"] = bars["close"] + 200.0
    features["po3_distribution_direction"] = 1.0
    alternate = features.copy()
    alternate["po3_distribution_direction"] = -1.0

    first, columns = observation_features(
        bars,
        features,
        (),
        observation_feature_allowlist=("atr_5",),
    )
    second, alternate_columns = observation_features(
        bars,
        alternate,
        (),
        observation_feature_allowlist=("atr_5",),
    )

    assert columns == alternate_columns == ["atr_5", "reachable_r"]
    np.testing.assert_array_equal(first, second)


def test_bundle_stores_volume_and_export_includes_it(tmp_path: Path) -> None:
    """Volume and tickvol survive the bundle round trip for chart exports."""
    from simulation.environment.bundles import bars_for_export, build_env_bundle
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=64)
    features = _make_features(bars)
    config = OmegaConf.create(
        {"env": {"strategy_actions": False, "obs_window": 10}, "data": {"raw_dir": str(tmp_path)}}
    )
    bundle_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        config,
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="volume-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    exported = bars_for_export(bundle_path)
    assert "volume" in exported.columns
    assert "tickvol" in exported.columns
    np.testing.assert_array_equal(
        exported["volume"].to_numpy(), bars["volume"].to_numpy(dtype=np.float64)
    )
    np.testing.assert_array_equal(
        exported["tickvol"].to_numpy(), bars["tickvol"].to_numpy(dtype=np.float64)
    )
