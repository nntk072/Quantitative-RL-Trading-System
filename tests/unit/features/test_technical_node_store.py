"""Technical node store: content-addressed reuse, per-node invalidation and bounded parallelism.

Covers CAUSAL-FEATURE-GRAPH items 3, 4 and 11 for the eleven technical families. The example bars
are the tracked fixture; the higher timeframe is a five-minute resample of the same bars.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features
from features.pipeline.feature_registry import code_identity
from features.pipeline.technical_node_store import (
    MAX_BUILD_WORKERS,
    NodeOutputStore,
    build_technical_blocks,
    node_storage_key,
)
from features.technical import indicators as ind
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
ALL_NODES = tuple(
    f"{tf}.{family}"
    for tf in ("M1", "M5")
    for family in (
        "ema",
        "macd",
        "rsi",
        "atr",
        "adx",
        "bollinger",
        "stochastic",
        "returns",
        "realized_vol",
        "time",
        "atr_norm",
    )
)


def _example_bars() -> pd.DataFrame:
    frame = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(frame, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    bars: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    return bars


def _five_minute(bars: pd.DataFrame) -> pd.DataFrame:
    return (
        bars.resample("5min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )


@pytest.fixture(scope="module")
def features_cfg() -> DictConfig:
    features = load_config().features
    assert isinstance(features, DictConfig)
    return features


@pytest.fixture(scope="module")
def frames() -> dict[str, pd.DataFrame]:
    bars = _example_bars().iloc[:900]
    return {"M1": bars, "M5": _five_minute(bars)}


def _changed(cfg: DictConfig, **values: int) -> DictConfig:
    changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for key, value in values.items():
        OmegaConf.update(changed, key, value)
    return changed  # type: ignore[return-value]


@pytest.mark.parametrize("workers", [1, MAX_BUILD_WORKERS])
def test_each_block_equals_build_indicators_on_its_bars(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, workers: int
) -> None:
    blocks, report = build_technical_blocks(frames, features_cfg, max_workers=workers)
    for tf, bars in frames.items():
        pd.testing.assert_frame_equal(
            blocks[tf], ind.build_indicators(bars, features_cfg), check_exact=True
        )
    assert report.reused == ()
    assert report.computed == ALL_NODES


def test_second_build_reuses_every_stored_node_with_identical_values(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    first, first_report = build_technical_blocks(frames, features_cfg, store=store)
    second, second_report = build_technical_blocks(frames, features_cfg, store=store)
    assert first_report.computed == ALL_NODES
    assert second_report.computed == ()
    assert second_report.reused == ALL_NODES
    for tf in frames:
        pd.testing.assert_frame_equal(first[tf], second[tf], check_exact=True)


def test_in_process_store_reuses_nodes_without_a_directory(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig
) -> None:
    store = NodeOutputStore()
    build_technical_blocks(frames, features_cfg, store=store)
    _, report = build_technical_blocks(frames, features_cfg, store=store)
    assert report.computed == ()


def test_changing_one_period_recomputes_only_that_family_on_each_timeframe(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    build_technical_blocks(frames, features_cfg, store=store)
    changed = _changed(features_cfg, rsi_period=9)
    blocks, report = build_technical_blocks(frames, changed, store=store)
    assert report.computed == ("M1.rsi", "M5.rsi")
    assert set(report.reused) == set(ALL_NODES) - {"M1.rsi", "M5.rsi"}
    for tf, bars in frames.items():
        pd.testing.assert_frame_equal(
            blocks[tf], ind.build_indicators(bars, changed), check_exact=True
        )


def test_a_shared_period_recomputes_every_family_that_reads_it(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path / "nodes")
    build_technical_blocks(frames, features_cfg, store=store)
    changed = _changed(features_cfg, atr_period=7)
    _, report = build_technical_blocks(frames, changed, store=store)
    assert report.computed == ("M1.atr", "M1.atr_norm", "M5.atr", "M5.atr_norm")


@pytest.mark.parametrize("damage", ["sidecar", "parquet"])
def test_a_damaged_store_entry_is_recomputed_and_never_returned(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, tmp_path: Path, damage: str
) -> None:
    root = tmp_path / "nodes"
    store = NodeOutputStore(root)
    expected, _ = build_technical_blocks(frames, features_cfg, store=store)
    for path in root.iterdir():
        if damage == "sidecar" and path.suffix == ".logical":
            path.write_text("0" * 64 + "\n", encoding="utf-8")
        if damage == "parquet" and path.suffix == ".parquet":
            path.write_bytes(b"not a parquet file")
    _, report = build_technical_blocks(frames, features_cfg, store=NodeOutputStore(root))
    assert report.computed == ALL_NODES
    rebuilt, _ = build_technical_blocks(frames, features_cfg, store=NodeOutputStore(root))
    for tf in frames:
        pd.testing.assert_frame_equal(expected[tf], rebuilt[tf], check_exact=True)


def test_storage_key_depends_on_node_hash_code_identity_and_cache_version() -> None:
    identity = code_identity()
    key = node_storage_key("a" * 64, identity)
    assert key == node_storage_key("a" * 64, identity)
    assert key != node_storage_key("b" * 64, identity)
    assert key != node_storage_key("a" * 64, identity + "x")


@pytest.mark.parametrize("workers", [0, MAX_BUILD_WORKERS + 1])
def test_worker_count_outside_the_bounded_pool_is_refused(
    frames: dict[str, pd.DataFrame], features_cfg: DictConfig, workers: int
) -> None:
    with pytest.raises(ValueError, match="build_workers"):
        build_technical_blocks(frames, features_cfg, max_workers=workers)


def test_build_features_with_node_store_and_workers_equals_the_plain_build(
    tmp_path: Path,
) -> None:
    cfg = load_config()
    bars = _example_bars().iloc[:900]
    plain = build_features(bars, cfg=cfg)
    stored = build_features(
        bars, cfg=cfg, node_store_dir=tmp_path / "nodes", build_workers=MAX_BUILD_WORKERS
    )
    pd.testing.assert_frame_equal(plain, stored, check_exact=True)


def test_build_features_after_a_period_change_equals_the_plain_build_for_that_config(
    tmp_path: Path,
) -> None:
    cfg = load_config()
    bars = _example_bars().iloc[:900]
    build_features(bars, cfg=cfg, node_store_dir=tmp_path / "nodes")
    changed = _changed(cfg, **{"features.rsi_period": 9})
    stored = build_features(bars, cfg=changed, node_store_dir=tmp_path / "nodes")
    plain = build_features(bars, cfg=changed)
    pd.testing.assert_frame_equal(plain, stored, check_exact=True)


def test_build_features_refuses_a_worker_count_outside_the_pool() -> None:
    with pytest.raises(ValueError, match="build_workers"):
        build_features(_example_bars().iloc[:50], cfg=load_config(), build_workers=0)
