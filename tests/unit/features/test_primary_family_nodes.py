"""Node reuse, bounded parallel execution and equivalence of the primary families (CAUSAL-FEATURE-GRAPH items 3, 4, 11).

The primary families are session levels, the previous-day range, ATR(5), volume spike, wick ratio
and sweep velocity. Their frames must equal the inline computations column for column and value for
value. A rebuild must reuse each family whose content hash is unchanged, recompute the others, and
never accept a stored entry whose logical hash does not verify.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features
from features.pipeline.feature_graph import FeatureNode
from features.pipeline.feature_registry import registry_nodes
from features.pipeline.primary_family_nodes import (
    PREV_DAY_COLUMNS,
    PRIMARY_FAMILIES,
    SESSION_COLUMNS,
    build_primary_families,
)
from features.pipeline.technical_node_store import MAX_BUILD_WORKERS, NodeOutputStore
from features.technical.indicators import atr, sweep_velocity, volume_spike, wick_ratio
from features.technical.structure import detect_session_levels
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
ALL_FAMILIES = {f"M1.{family}" for family in PRIMARY_FAMILIES}


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    return load_config()


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    frame: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    frame.index = pd.DatetimeIndex(frame.pop("event_time"))
    return frame


def _nodes(cfg: DictConfig) -> dict[str, FeatureNode]:
    return {node.node_id: node for node in registry_nodes(cfg.features, with_activity=True)}


def _with(cfg: DictConfig, features: dict[str, object]) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create({"features": features}))  # type: ignore[return-value]


def test_family_frames_equal_the_inline_computations(bars: pd.DataFrame) -> None:
    frames, report = build_primary_families(bars)
    assert set(frames) == set(PRIMARY_FAMILIES)
    assert report.reused == ()
    assert set(report.computed) == ALL_FAMILIES
    levels = detect_session_levels(bars)
    pd.testing.assert_frame_equal(
        frames["session_levels"], levels[list(SESSION_COLUMNS)], check_exact=True
    )
    pd.testing.assert_frame_equal(
        frames["prev_day_range"], levels[list(PREV_DAY_COLUMNS)], check_exact=True
    )
    pd.testing.assert_frame_equal(
        frames["atr_5"], atr(bars, period=5).rename("atr_5").to_frame(), check_exact=True
    )
    pd.testing.assert_frame_equal(
        frames["wick_ratio"], wick_ratio(bars).rename("wick_ratio").to_frame(), check_exact=True
    )
    velocity = sweep_velocity(
        bars,
        london_high=levels["london_high"],
        london_low=levels["london_low"],
        asian_high=levels["asian_high"],
        asian_low=levels["asian_low"],
        atr_period=5,
    )
    pd.testing.assert_frame_equal(frames["sweep_velocity"], velocity, check_exact=True)


def test_volume_spike_equals_its_inline_definition_on_the_activity_series(
    bars: pd.DataFrame,
) -> None:
    from market_data.transforms.activity import activity_series

    activity = activity_series(bars)
    assert activity is not None
    frames, _ = build_primary_families(bars)
    expected = volume_spike(activity, window=20)
    pd.testing.assert_series_equal(
        frames["volume_spike"]["volume_spike"], expected.rename("volume_spike"), check_exact=True
    )


def test_second_build_reuses_every_primary_family(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    first, first_report = build_primary_families(bars, nodes=_nodes(cfg), store=store)
    assert set(first_report.computed) == ALL_FAMILIES
    second, second_report = build_primary_families(bars, nodes=_nodes(cfg), store=store)
    assert set(second_report.reused) == ALL_FAMILIES
    assert second_report.computed == ()
    for family in first:
        pd.testing.assert_frame_equal(second[family], first[family], check_exact=True)


def test_a_technical_config_change_reuses_the_primary_families(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    build_primary_families(bars, nodes=_nodes(cfg), store=store)
    changed = _with(cfg, {"rsi_period": int(cfg.features.rsi_period) + 3})
    _, report = build_primary_families(bars, nodes=_nodes(changed), store=store)
    assert set(report.reused) == ALL_FAMILIES
    assert report.computed == ()


def test_a_change_of_the_bars_recomputes_every_primary_family(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    build_primary_families(bars, nodes=_nodes(cfg), store=store)
    corrected = bars.copy()
    corrected.loc[corrected.index[10], "close"] = float(corrected["close"].iloc[10]) + 0.5
    _, report = build_primary_families(corrected, nodes=_nodes(cfg), store=store)
    assert set(report.computed) == ALL_FAMILIES
    assert report.reused == ()


def test_an_activity_column_change_is_a_source_change(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    build_primary_families(bars, nodes=_nodes(cfg), store=store)
    with_ticks = bars.copy()
    with_ticks["tick_count"] = (bars["volume"] + 7.0).to_numpy()
    _, report = build_primary_families(with_ticks, nodes=_nodes(cfg), store=store)
    assert "M1.volume_spike" in report.computed


def test_missing_activity_marks_volume_spike_unavailable(bars: pd.DataFrame) -> None:
    no_activity = bars[["open", "high", "low", "close"]]
    frames, report = build_primary_families(no_activity)
    assert "volume_spike" not in frames
    assert report.unavailable == ("M1.volume_spike",)
    assert "M1.volume_spike" not in report.computed


def test_corrupt_store_entries_are_recomputed_not_returned(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    root = tmp_path / "nodes"
    store = NodeOutputStore(root)
    first, _ = build_primary_families(bars, nodes=_nodes(cfg), store=store)
    for sidecar in root.glob("*.logical"):
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    second, report = build_primary_families(bars, nodes=_nodes(cfg), store=store)
    assert report.reused == ()
    assert set(report.computed) == ALL_FAMILIES
    for family in first:
        pd.testing.assert_frame_equal(second[family], first[family], check_exact=True)


@pytest.mark.parametrize("workers", [1, 2, MAX_BUILD_WORKERS])
def test_bounded_pool_output_does_not_depend_on_the_worker_count(
    bars: pd.DataFrame, workers: int
) -> None:
    reference, _ = build_primary_families(bars, max_workers=1)
    pooled, _ = build_primary_families(bars, max_workers=workers)
    assert list(pooled) == list(reference)
    for family in reference:
        pd.testing.assert_frame_equal(pooled[family], reference[family], check_exact=True)


@pytest.mark.parametrize("workers", [0, MAX_BUILD_WORKERS + 1])
def test_the_pool_refuses_a_worker_count_outside_its_bound(
    bars: pd.DataFrame, workers: int
) -> None:
    with pytest.raises(ValueError, match="build_workers"):
        build_primary_families(bars, max_workers=workers)


def test_build_features_with_the_node_store_and_workers_equals_the_plain_build(
    bars: pd.DataFrame, cfg: DictConfig, tmp_path: Path
) -> None:
    plain = build_features(bars, cfg=cfg)
    store_dir = tmp_path / "nodes"
    cold = build_features(bars, cfg=cfg, node_store_dir=store_dir, build_workers=MAX_BUILD_WORKERS)
    warm = build_features(bars, cfg=cfg, node_store_dir=store_dir, build_workers=2)
    pd.testing.assert_frame_equal(cold, plain, check_exact=True)
    pd.testing.assert_frame_equal(warm, plain, check_exact=True)
    assert list(warm.columns) == list(plain.columns)
