"""Full-pipeline build_features test with golden-file regression.

Exercises build_features() end-to-end with the default config on a small
deterministic dataset, verifies the output schema and data quality, and
regresses against a SHA256 golden hash so a silent schema change fails CI.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration import load_config
from features import (
    FEATURE_CACHE_VERSION,
    FuturesFeatureIdentity,
    InputSchema,
    build_features,
    input_view_from_frame,
    select_legacy_obs_columns,
    select_obs_columns,
)
from features.technical.indicators import volume_spike


@pytest.fixture
def deterministic_bars() -> pd.DataFrame:
    """Deterministic M1 bars (seed=0) spanning Asian+London+NY sessions."""
    n = 600
    idx = pd.date_range("2025-01-06 01:05", periods=n, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(0)
    close = 20000.0 + np.cumsum(rng.normal(0, 2, n))
    df = pd.DataFrame(
        {
            "open": close - rng.uniform(0, 1, n),
            "high": close + rng.uniform(0, 2, n),
            "low": close - rng.uniform(0, 2, n),
            "close": close,
            "tickvol": rng.integers(10, 200, n),
            "volume": rng.integers(1000, 5000, n),
            "vol": np.zeros(n, dtype=int),
            "spread": np.full(n, 0.6),
            "gap_flag": False,
            "session_id": 0,
        },
        index=idx,
    )
    df.index.name = "datetime"
    return df


def _default_cfg() -> dict[str, Any]:
    """Minimal default config matching config/base/default.yaml features block."""
    return {
        "features": {
            "ema_periods": [9, 13, 21, 50, 200],
            "rsi_period": 14,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "atr_period": 14,
            "adx_period": 14,
            "bb_period": 20,
            "bb_std": 2.0,
            "stoch_k": 14,
            "stoch_d": 3,
            "vwap_session": False,
            "return_horizons": [1, 5, 15, 30],
            "realized_vol_period": 20,
            "smt_swing_period": 5,
            "smt_corr_window": 20,
            "zscore_window": 252,
            "htf_timeframes": ["M5", "M15", "H1"],
            "include_po3": False,
            "include_fvg_ifvg": False,
            "include_po3_full": False,
            "include_strategy_state": False,
            "po3_reference_mode": "m1_legacy",
            "include_session_ohlc": False,
        }
    }


class TestBuildFeaturesPipeline:
    """End-to-end build_features pipeline tests."""

    def test_h1_swing_distance_uses_close_aligned_levels(
        self, deterministic_bars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forming H1 source bar must not update M1 swing-distance features."""
        import features.pipeline.feature_matrix_builder as builder
        import features.pipeline.structure_stage as structure_stage

        cutoff = deterministic_bars.index[300]
        aligned_low = pd.Series(90.0, index=deterministic_bars.index)
        aligned_low.loc[cutoff:] = 110.0
        aligned_high = pd.Series(120.0, index=deterministic_bars.index)

        real_structure_stage = structure_stage.append_structure_features

        def add_structure(
            primary: pd.DataFrame,
            features: pd.DataFrame,
            **kwargs: Any,
        ) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, pd.DataFrame]]:
            # The real stage supplies every declared column; only the H1 levels are replaced by the
            # close-aligned values under test.
            features, structure, _ = real_structure_stage(primary, features, **kwargs)
            features = features.copy()
            features["H1_last_swing_low"] = aligned_low
            features["H1_last_swing_high"] = aligned_high
            raw_levels = pd.DataFrame(
                {"last_swing_high": [120.0], "last_swing_low": [110.0]},
                index=pd.DatetimeIndex([primary.index[0]]),
            )
            return features, structure, {"H1": raw_levels}

        monkeypatch.setattr(builder, "append_structure_features", add_structure)
        cfg = cast(
            DictConfig,
            OmegaConf.merge(
                OmegaConf.create(_default_cfg()),
                OmegaConf.create(
                    {"features": {"structure": {"enabled": True, "timeframes": ["H1"]}}}
                ),
            ),
        )

        features = build_features(deterministic_bars, cfg=cfg)
        before_confirmation = cutoff - pd.Timedelta(minutes=1)
        expected_distance = (
            deterministic_bars.loc[before_confirmation, "close"] - 90.0
        ) / features.loc[before_confirmation, "atr_5"]

        assert features.loc[before_confirmation, "H1_last_swing_low"] == 90.0
        assert features.loc[before_confirmation, "H1_dist_to_swing_low_atr"] == pytest.approx(
            expected_distance
        )

    def test_inferred_futures_config_delays_htf_values_until_source_print_availability(
        self, deterministic_bars: pd.DataFrame
    ) -> None:
        bars = deterministic_bars.tz_convert("UTC")
        cfg = OmegaConf.merge(
            OmegaConf.create(_default_cfg()),
            OmegaConf.create(
                {
                    "data": {"asset_class": "futures"},
                    "features": {"ema_periods": [2], "htf_timeframes": ["M5"], "zscore_window": 5},
                }
            ),
        )
        identity = FuturesFeatureIdentity(
            contract_mapping_sha256="a" * 64,
            calendar_revision_sha256="b" * 64,
            roll_rule_id="fixture:calendar-roll.v1",
            roll_rule_sha256="c" * 64,
            roll_ledger_sha256="d" * 64,
        )
        available_at = pd.Series(bars.index + pd.Timedelta(minutes=60), index=bars.index)
        complete = pd.Series(True, index=bars.index)

        features = build_features(
            bars,
            cfg=cast(DictConfig, cfg),
            futures_identity=identity,
            timeframe_available_at={"M5": available_at},
            timeframe_source_complete={"M5": complete},
        )

        assert pd.isna(features.loc[bars.index[50], "M5_ema_2"])
        assert pd.notna(features.loc[bars.index[150], "M5_ema_2"])

    def test_survival_overlay_builds_setup_flags_for_all_timeframes(
        self, deterministic_bars: pd.DataFrame
    ) -> None:
        from configuration import load_config
        from decisioning.trade_setup import (
            TRADE_SETUP_DIRECTIONS,
            TRADE_SETUP_IDEAS,
            TRADE_SETUP_TIMEFRAMES,
        )

        cfg = load_config(config_path="config/research/survival_qualification.yaml")
        assert cfg.features.entry_ideas.enabled is True
        features = build_features(deterministic_bars, cfg=cfg)
        observation = select_obs_columns(features)
        expected = {
            f"entry_idea_{idea}_{timeframe}_{'long' if direction == 1 else 'short'}"
            for idea in TRADE_SETUP_IDEAS
            for timeframe in TRADE_SETUP_TIMEFRAMES
            for direction in TRADE_SETUP_DIRECTIONS
        }

        assert len(expected) == 108
        assert expected.issubset(set(map(str, features.columns)))
        assert expected.issubset(set(map(str, observation.columns)))

    def test_default_config_enables_all_timeframe_swing_levels_and_targets(self) -> None:
        cfg = OmegaConf.load("config/base/default.yaml")
        all_timeframes = ["M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"]

        assert cfg.features.structure.enabled is True
        assert list(cfg.features.structure.timeframes) == all_timeframes
        assert list(cfg.risk.target_timeframes) == all_timeframes

    def test_all_timeframe_swing_levels_are_built(self, deterministic_bars: pd.DataFrame) -> None:
        merged = OmegaConf.merge(
            OmegaConf.create(_default_cfg()),
            OmegaConf.create(
                {
                    "features": {
                        "htf_timeframes": [
                            "M3",
                            "M5",
                            "M10",
                            "M15",
                            "M30",
                            "H1",
                            "H4",
                            "D1",
                        ],
                        "structure": {
                            "enabled": True,
                            "timeframes": [
                                "M3",
                                "M5",
                                "M10",
                                "M15",
                                "M30",
                                "H1",
                                "H4",
                                "D1",
                            ],
                        },
                    }
                }
            ),
        )
        assert isinstance(merged, DictConfig)
        cfg = merged
        feat = build_features(deterministic_bars, cfg=cfg)
        cols = set(map(str, feat.columns))

        for timeframe in ("M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"):
            assert f"{timeframe}_last_swing_high" in cols
            assert f"{timeframe}_last_swing_low" in cols
            assert f"{timeframe}_dist_to_swing_high_atr" in cols
            assert f"{timeframe}_dist_to_swing_low_atr" in cols

    def test_all_entry_idea_contexts_reach_observation_without_raw_prices(
        self, deterministic_bars: pd.DataFrame, tmp_path: Path
    ) -> None:
        cfg = cast(
            DictConfig,
            OmegaConf.merge(
                OmegaConf.create(_default_cfg()),
                OmegaConf.create(
                    {
                        "features": {
                            "htf_timeframes": ["M5"],
                            "include_fvg_ifvg": True,
                            "fvg_timeframes": ["M1", "M5"],
                            "order_blocks": {"enabled": True, "timeframes": ["M1", "M5"]},
                            "entry_ideas": {
                                "enabled": True,
                                "timeframes": ["M1", "M5"],
                                "retracement_low": 0.5,
                                "retracement_high": 0.786,
                            },
                        },
                    }
                ),
            ),
        )

        cache_path = tmp_path / "features.parquet"
        features = build_features(deterministic_bars, cfg=cfg, cache_path=cache_path)
        observation = select_obs_columns(features)

        assert features.columns.is_unique
        assert cache_path.is_file()
        pd.testing.assert_frame_equal(pd.read_parquet(cache_path), features, check_freq=False)
        for column in (
            "entry_idea_po3_long",
            "entry_idea_order_block_long",
            "entry_idea_standard_deviation_long",
            "entry_idea_fvg_retest_long",
            "M5_ob_bull_retest",
            "M5_fvg_retest_bull",
            "M5_standard_deviation_entry_long",
            "M5_standard_deviation_leg_direction",
            "M5_standard_deviation_level_0_786_distance",
        ):
            assert column in observation.columns
        assert "standard_deviation_band_low" in features
        assert "M5_standard_deviation_band_low" in features
        assert "standard_deviation_band_low" not in observation
        assert "M5_standard_deviation_band_low" not in observation
        assert "M5_standard_deviation_level_0_786_price" not in observation
        for column in (
            "M5_ob_bull_retest_confirmed_at_time_ns",
            "M5_fvg_bull_retest_confirmed_at_time_ns",
            "M5_fvg_bull_retest_origin_time_ns",
            "M5_standard_deviation_leg_start_time_ns",
        ):
            assert column in features.columns
            assert column not in observation.columns

    def test_replot_feature_config_rebuilds_recorded_swing_retracement(self) -> None:
        from evaluation.reporting.order_chart_regeneration import (
            _chart_feature_config,
            _standard_deviation_timeframes,
        )

        trades = pd.DataFrame(
            [
                {
                    "type": "open",
                    "entry_ideas": "['standard_deviation']",
                    "entry_idea_timeframes": "{'standard_deviation': ['M5', 'H1']}",
                },
                {
                    "type": "open",
                    "entry_ideas": "['order_block']",
                    "entry_idea_timeframes": "{'order_block': ['M3']}",
                },
            ]
        )

        timeframes = _standard_deviation_timeframes(trades)
        config = _chart_feature_config(
            OmegaConf.create(_default_cfg()),
            order_block_timeframes=(),
            fvg_timeframes=(),
            ifvg_timeframes=(),
            swing_timeframes=(),
            standard_deviation_timeframes=timeframes,
        )

        assert timeframes == ("M5", "H1")
        assert config.features.entry_ideas.enabled is True
        assert list(config.features.entry_ideas.timeframes) == ["M5", "H1"]

    def test_pipeline_produces_frame(self, deterministic_bars: pd.DataFrame) -> None:
        """build_features returns a DataFrame with the same length as input."""
        cfg = OmegaConf.create(_default_cfg())
        feat = build_features(deterministic_bars, cfg=cfg)
        assert isinstance(feat, pd.DataFrame)
        assert len(feat) == len(deterministic_bars)

    def test_raw_input_view_bypasses_handcrafted_feature_pipeline(
        self, deterministic_bars: pd.DataFrame
    ) -> None:
        """Raw and engineered inputs share a view boundary."""
        raw_schema = InputSchema("raw-close-volume", "v1", "raw_market", ("close", "volume"))
        raw_view = input_view_from_frame(
            deterministic_bars, dataset_id="synthetic-m1", schema=raw_schema
        )

        engineered = build_features(deterministic_bars, cfg=OmegaConf.create(_default_cfg()))
        feature_schema = InputSchema("ema-rsi", "v1", "handcrafted_features", ("ema_9", "rsi"))
        feature_view = input_view_from_frame(
            engineered, dataset_id="synthetic-m1", schema=feature_schema
        )

        def consume(view: Any) -> tuple[str, int, int]:
            return view.schema.kind, len(view.values), len(view.schema.columns)

        assert consume(raw_view) == ("raw_market", len(deterministic_bars), 2)
        assert consume(feature_view) == (
            "handcrafted_features",
            len(deterministic_bars),
            2,
        )

    def test_expected_base_columns_present(self, deterministic_bars: pd.DataFrame) -> None:
        """Default config produces indicator + structure + session columns."""
        cfg = OmegaConf.create(_default_cfg())
        feat = build_features(deterministic_bars, cfg=cfg)
        cols = set(map(str, feat.columns))
        # Indicator columns
        assert "ret_1" in cols
        assert "rsi" in cols
        assert "atr" in cols
        assert "ema_9" in cols
        assert "ema_200" in cols
        assert "macd" in cols
        # Structure levels
        assert "last_swing_high" in cols
        assert "last_swing_low" in cols
        # Session levels
        assert "asian_high" in cols
        assert "asian_low" in cols
        assert "volume_spike" in cols
        assert "atr_5" in cols
        assert "vwap_dist" not in cols
        # HTF blocks
        assert any(c.startswith("M5_") for c in cols)
        assert any(c.startswith("M15_") for c in cols)
        assert any(c.startswith("H1_") for c in cols)

    def test_volume_spike_uses_canonical_tick_activity_when_volume_is_zero(
        self, deterministic_bars: pd.DataFrame
    ) -> None:
        bars = deterministic_bars.iloc[:100].copy()
        bars["volume"] = 0.0
        bars["vol"] = 0.0
        bars["tickvol"] = np.arange(1, len(bars) + 1, dtype=float)
        cfg = OmegaConf.create(_default_cfg())
        cfg.features.htf_timeframes = []
        cfg.features.structure = {"enabled": False, "timeframes": []}

        features = build_features(bars, cfg=cfg)
        expected = volume_spike(bars["tickvol"], window=20).reindex(features.index)

        pd.testing.assert_series_equal(features["volume_spike"], expected, check_names=False)

    def test_no_unexpected_nan_in_body(self, deterministic_bars: pd.DataFrame) -> None:
        """After the warm-up window, features should not be all-NaN."""
        cfg = OmegaConf.create(_default_cfg())
        feat = build_features(deterministic_bars, cfg=cfg)
        body = feat.iloc[252:]  # skip zscore warm-up
        non_nan_cols = body.columns[body.notna().any()]
        assert len(non_nan_cols) > 10, "Too many all-NaN columns in body"

    def test_no_inf_in_output(self, deterministic_bars: pd.DataFrame) -> None:
        """build_features output should not contain Inf values."""
        cfg = OmegaConf.create(_default_cfg())
        feat = build_features(deterministic_bars, cfg=cfg)
        numeric = feat.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any()

    def test_determinism(self, deterministic_bars: pd.DataFrame) -> None:
        """Two calls with the same input produce identical output."""
        cfg = OmegaConf.create(_default_cfg())
        feat1 = build_features(deterministic_bars, cfg=cfg)
        feat2 = build_features(deterministic_bars, cfg=cfg)
        pd.testing.assert_frame_equal(feat1, feat2, rtol=1e-12)

    def test_cache_version_matches(self) -> None:
        """FEATURE_CACHE_VERSION is a non-empty string."""
        assert isinstance(FEATURE_CACHE_VERSION, str)
        assert len(FEATURE_CACHE_VERSION) > 0

    def test_configured_mtf_swing_candidates_are_exposed_but_not_observations(
        self, deterministic_bars: pd.DataFrame
    ) -> None:
        cfg_dict = _default_cfg()
        cfg = cast(
            DictConfig,
            OmegaConf.merge(
                OmegaConf.create(cfg_dict),
                OmegaConf.create({"costs": {"point_size": 0.01}}),
                OmegaConf.load("config/features/pd_context_mtf_swing_candidates.yaml"),
            ),
        )

        features = build_features(deterministic_bars, cfg=cfg)
        candidates = [
            f"{timeframe}_swing_{side}_candidate_{slot}{suffix}"
            for timeframe in ("M5", "M15", "H1")
            for side in ("high", "low")
            for slot in range(1, 4)
            for suffix in ("", "_pivot_time_ms", "_confirmed_at_ms", "_age_bars")
        ]
        assert set(candidates).issubset(features.columns)
        assert features[candidates].notna().any().any()
        assert set(candidates).isdisjoint(select_obs_columns(features).columns)
        decision_ms = features.index.to_numpy(dtype="datetime64[ns]").view(np.int64) // 1_000_000
        for timeframe in ("M5", "M15", "H1"):
            for side in ("high", "low"):
                for slot in range(1, 4):
                    name = f"{timeframe}_swing_{side}_candidate_{slot}"
                    price = features[name]
                    pivot = features[f"{name}_pivot_time_ms"]
                    confirmed = features[f"{name}_confirmed_at_ms"]
                    age = features[f"{name}_age_bars"]
                    valid = price.notna()
                    valid_decisions = decision_ms[valid.to_numpy()]
                    assert (pivot.loc[valid].to_numpy() <= confirmed.loc[valid].to_numpy()).all()
                    assert (confirmed.loc[valid].to_numpy() <= valid_decisions).all()
                    assert (age.loc[valid].to_numpy() >= 0.0).all()

    def test_absolute_event_metadata_is_not_exposed_as_model_features(self) -> None:
        index = pd.date_range("2025-01-01", periods=2, freq="1min")
        features = pd.DataFrame(
            {
                "po3_ifvg_time_ns": [1.7e18, 1.7e18 + 60_000_000_000],
                "M5_sweep_high_pivot_time_ns": [1.7e18, 1.7e18 + 300_000_000_000],
                "sweep_low_confirmed_at_ns": [1.7e18, 1.7e18 + 60_000_000_000],
                "M5_swing_high_candidate_1_pivot_time_ms": [1.7e12, 1.7e12 + 300_000],
                "previous_session_completed_at_ns": [1.7e18, 1.7e18 + 86_400_000_000_000],
                "po3_ifvg_fvg_origin_bar": [1000.0, 1001.0],
                "po3_setup_id": [42.0, 42.0],
                "po3_ifvg_age": [1.0, 2.0],
                "po3_ifvg_active": [1.0, 1.0],
            },
            index=index,
        )

        observed = select_obs_columns(features)
        legacy_observed = select_legacy_obs_columns(features)

        assert list(observed.columns) == ["po3_ifvg_age", "po3_ifvg_active"]
        assert "po3_ifvg_time_ns" in legacy_observed.columns
        assert "M5_sweep_high_pivot_time_ns" not in legacy_observed.columns

    def test_final_mtf_swing_profile_merges_with_default_config(self) -> None:
        base = OmegaConf.load("config/base/default.yaml")
        overlay = OmegaConf.load("config/features/pd_context_mtf_swing_candidates.yaml")

        merged = OmegaConf.merge(base, overlay)

        assert merged.features.structure.enabled is True
        assert list(merged.features.structure.timeframes) == [
            "M3",
            "M5",
            "M10",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
        ]
        assert merged.features.structure.swing_candidate_count == 3
        assert merged.features.structure.candidate_price_increment is None
        assert merged.costs.point_size == 0.01

    @pytest.mark.parametrize(
        ("entry_settings", "message"),
        [
            (
                {"retracement_low": 0.8, "retracement_high": 0.7},
                "entry-idea retracement bounds must satisfy",
            ),
            ({"timeframes": ["M2"]}, "unsupported entry-idea timeframe: M2"),
        ],
    )
    def test_feature_pipeline_rejects_invalid_entry_idea_configuration(
        self,
        deterministic_bars: pd.DataFrame,
        entry_settings: dict[str, Any],
        message: str,
    ) -> None:
        cfg_data = _default_cfg()
        cfg_data["features"]["entry_ideas"] = {"enabled": True, **entry_settings}

        with pytest.raises(ValueError, match=message):
            build_features(deterministic_bars, cfg=OmegaConf.create(cfg_data))

    def test_htf_sweep_metadata_and_audit_sidecar_are_cached(
        self, deterministic_bars: pd.DataFrame, tmp_path: Any
    ) -> None:
        cfg_data = _default_cfg()
        cfg_data["features"]["include_strategy_state"] = True
        cfg_data["features"]["po3_reference_mode"] = "htf_confirmed"
        cfg_data["features"]["po3_reference_timeframes"] = [
            "M5",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
        ]
        cfg_data["features"]["po3_phase_mode"] = "reclaim_then_ifvg"
        cfg_data["strategy"] = {
            "ifvg": {
                "max_age_bars": 50,
                "close_through_threshold": 0.0,
                "require_opposing_fvg": True,
            }
        }
        cfg = OmegaConf.create(cfg_data)
        cache_path = tmp_path / "features.parquet"

        features = build_features(deterministic_bars, cfg=cfg, cache_path=cache_path)
        cached = build_features(deterministic_bars, cfg=cfg, cache_path=cache_path)

        assert "sweep_low_ref_tf_code" in features
        assert "sweep_low_confirmed_at_ns" in features
        assert "po3_distribution_started" in features
        assert (tmp_path / "features.parquet.htf_sweeps.parquet").exists()
        pd.testing.assert_frame_equal(features, cached, check_freq=False)

    def test_golden_hash_matches(self, deterministic_bars: pd.DataFrame) -> None:
        """Regression test: feature matrix SHA256 matches golden value."""
        cfg = OmegaConf.create(_default_cfg())
        feat = build_features(deterministic_bars, cfg=cfg)
        hasher = hashlib.sha256()
        hasher.update(json.dumps(list(map(str, feat.columns))).encode())
        hasher.update(str(feat.shape).encode())
        sample = feat.iloc[::10].round(6)
        hasher.update(np.asarray(pd.util.hash_pandas_object(sample).values).tobytes())
        golden = hasher.hexdigest()
        assert golden == _GOLDEN_HASH, (
            f"Feature golden hash mismatch.\n"
            f"  Expected: {_GOLDEN_HASH}\n"
            f"  Got:      {golden}\n"
            f"  If intentional, update _GOLDEN_HASH."
        )


# Primary EMA levels stay raw (exits compare them with price).
_GOLDEN_HASH = "2a148b3fe4c10b7f4972bcea84a21ebf6ff95e8a9ae5ec5c37ad6782ba211720"


# Observation selection must not expose absolute price levels or VWAP.
LEVEL_COLUMNS = [
    "swing_high_1",
    "swing_low_3",
    "asian_ct_open",
    "london_ct_high",
    "ny_ct_close",
    "yesterday_high",
    "lastweek_low",
    "prev_ny_high",
    "yesterday_q_upper_outer",
    "lastweek_q_lower_inner",
    "ema_9",
    "ema_200",
    "bb_mid",
    "H1_ema_50",
    "D1_bb_mid",
    "M5_ema_21",
]
SCALE_FREE_COLUMNS = [
    "ema_9_dist",
    "ema_9_slope",
    "bb_pct_b",
    "bb_width",
    "atr_norm_price",
    "H1_ema_50_dist",
    "yesterday_dist_atr",
    "rsi",
]


def _level_bars(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    index = pd.date_range("2025-01-06 10:00", periods=n, freq="1min", tz="Etc/GMT-3")
    close = 22_000.0 + np.cumsum(rng.normal(0.0, 2.0, n))
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "tickvol": rng.integers(10, 200, n),
            "volume": 0,
            "spread": 0.6,
            "gap_flag": False,
            "session_id": 0,
        },
        index=index,
    )


def _level_frame(scale: float) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 20
    data: dict[str, np.ndarray[Any, Any]] = {}
    for column in LEVEL_COLUMNS:
        data[column] = (22_000.0 + rng.normal(0.0, 50.0, n)) * scale
    for column in SCALE_FREE_COLUMNS:
        data[column] = rng.normal(0.0, 1.0, n)
    return pd.DataFrame(data)


def test_selected_observation_is_invariant_to_price_scale() -> None:
    base = select_obs_columns(_level_frame(1.0))
    scaled = select_obs_columns(_level_frame(7.5))

    assert list(base.columns) == SCALE_FREE_COLUMNS
    pd.testing.assert_frame_equal(base, scaled)


def test_selected_observation_drops_price_levels_but_frame_keeps_them() -> None:
    features = _level_frame(1.0)
    selected = select_obs_columns(features)

    assert set(LEVEL_COLUMNS).isdisjoint(selected.columns)
    assert set(LEVEL_COLUMNS) <= set(features.columns)


def test_legacy_selection_keeps_price_levels_for_old_checkpoints() -> None:
    legacy = select_legacy_obs_columns(_level_frame(1.0))

    assert set(LEVEL_COLUMNS) <= set(legacy.columns)


def test_allowlist_cannot_request_a_dropped_price_level() -> None:
    with pytest.raises(ValueError, match="missing or non-observation"):
        select_obs_columns(_level_frame(1.0), observation_feature_allowlist=["ema_9"])


def test_feature_cache_version_moved_past_price_level_observations() -> None:
    assert FEATURE_CACHE_VERSION != "v50-smt-rsi-edge-semantics"


@pytest.mark.parametrize("include_session_ohlc", [False, True])
def test_default_config_builds_no_vwap_and_no_price_level_observations(
    include_session_ohlc: bool,
) -> None:
    cfg = load_config()
    assert cfg.features.vwap_session is False
    cfg.features.include_session_ohlc = include_session_ohlc

    features = build_features(_level_bars(600), cfg=cfg)
    observation = select_obs_columns(features, list(cfg.strategy.get("raw_columns", [])))

    assert not [c for c in features.columns if "vwap" in str(c)]
    assert not [c for c in observation.columns if "vwap" in str(c)]
    level = re.compile(r"^(?:[A-Z]+\d+_)?(?:ema_\d+|bb_mid)$")
    assert any(level.match(str(c)) for c in features.columns)
    assert not [c for c in observation.columns if level.match(str(c))]


def test_observation_compresses_unbounded_atr_ratios_without_touching_the_frame() -> None:
    """A swing 5,926 M1-ATRs away must not dominate the model input."""
    features = pd.DataFrame(
        {
            "H4_dist_to_swing_low_atr": [5926.0, -3.0, np.nan],
            "sweep_velocity_bullish": [388.0, 0.0, 1.0],
            "atr_5": [224.0, 2.0, 3.0],
            "rsi_14": [30.0, 2.0, -2.0],
        }
    )
    original = features.copy()

    observation = select_obs_columns(features)

    np.testing.assert_allclose(observation["atr_5"], np.log1p([224.0, 2.0, 3.0]))
    np.testing.assert_allclose(
        observation["H4_dist_to_swing_low_atr"], [np.log1p(5926.0), -np.log1p(3.0), np.nan]
    )
    np.testing.assert_allclose(
        observation["sweep_velocity_bullish"], [np.log1p(388.0), 0.0, np.log1p(1.0)]
    )
    pd.testing.assert_series_equal(observation["rsi_14"], features["rsi_14"])
    pd.testing.assert_frame_equal(features, original)


def test_observation_compresses_range_code_retracement_and_age_columns() -> None:
    """Point ranges, minute codes, retracement fractions and bar ages are log-compressed."""
    features = pd.DataFrame(
        {
            "asian_range": [2578.5, -1.0, 0.0],
            "ifvg_bull_confirmation_tf_code": [1440.0, 0.0, 5.0],
            "M30_standard_deviation_retracement_fraction": [443.25, -2.0, 0.5],
            "H1_sweep_low_age": [225.0, 0.0, 3.0],
            "volume_spike": [50.0, 1.0, 0.0],
        }
    )
    original = features.copy()

    observation = select_obs_columns(features)

    signed = np.array([2578.5, -1.0, 0.0])
    np.testing.assert_allclose(
        observation["asian_range"], np.sign(signed) * np.log1p(np.abs(signed))
    )
    np.testing.assert_allclose(
        observation["ifvg_bull_confirmation_tf_code"], np.log1p([1440.0, 0.0, 5.0])
    )
    np.testing.assert_allclose(
        observation["M30_standard_deviation_retracement_fraction"],
        np.sign([443.25, -2.0, 0.5]) * np.log1p(np.abs([443.25, -2.0, 0.5])),
    )
    np.testing.assert_allclose(observation["H1_sweep_low_age"], np.log1p([225.0, 0.0, 3.0]))
    np.testing.assert_allclose(observation["volume_spike"], np.log1p([50.0, 1.0, 0.0]))
    assert float(features["volume_spike"].iloc[0]) == 50.0
    pd.testing.assert_frame_equal(features, original)


def test_futures_identity_components_are_persisted_with_feature_fit_state(
    deterministic_bars: pd.DataFrame, tmp_path: Path
) -> None:
    identity = FuturesFeatureIdentity(
        contract_mapping_sha256="a" * 64,
        calendar_revision_sha256="b" * 64,
        roll_rule_id="fixture:calendar-roll.v1",
        roll_rule_sha256="c" * 64,
        roll_ledger_sha256="d" * 64,
    )
    cfg = OmegaConf.create(_default_cfg())
    cfg.data = {"asset_class": "futures"}
    train_mask = pd.Series(True, index=deterministic_bars.index)
    fit_state_path = tmp_path / "normalization.json"

    build_features(
        deterministic_bars,
        cfg=cfg,
        train_mask=train_mask,
        fit_state_path=fit_state_path,
        futures_identity=identity,
    )

    state = json.loads(fit_state_path.read_text(encoding="utf-8"))
    assert state["asset_class"] == "futures"
    assert state["futures_identity"] == identity.to_metadata()
