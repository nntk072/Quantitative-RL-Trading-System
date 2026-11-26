"""Declared feature layout equals the built matrix layout (CAUSAL-FEATURE-GRAPH items 1, 8, 9, 10).

The registry declares the default-on higher-timeframe structure blocks, and the build validates
those declarations against the matrix it produces: every declared output is present, in declaration
order, with its declared dtype. The logical content hash identifies a matrix independently of its
storage key, and a cached parquet is reused only when its logical content still matches.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features, feature_cache_content_hash, select_obs_columns
from features.pipeline.feature_cache_identity import (
    feature_cache_logical_path,
    feature_matrix_logical_hash,
)
from features.pipeline.feature_graph import (
    FeatureNode,
    OutputColumn,
    OutputLayoutError,
    assert_output_layout,
)
from features.pipeline.feature_registry import registry_nodes
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
HTF = ("M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")


def _example_bars() -> pd.DataFrame:
    frame = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(frame, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    bars: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    return bars


def _synthetic_m1(days: int = 6, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 1440
    index = pd.date_range("2025-01-06 00:00", periods=n, freq="min", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0.0, 0.1, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 0.05, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": rng.integers(1, 6, n).astype(float),
        },
        index=index,
    )


def _with(cfg: DictConfig, overrides: dict[str, object]) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create(overrides))  # type: ignore[return-value]


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    return load_config()


@pytest.fixture(scope="module")
def default_build(cfg: DictConfig) -> pd.DataFrame:
    return build_features(_example_bars(), cfg=cfg)


def _node(node_id: str, outputs: tuple[str, ...]) -> FeatureNode:
    return FeatureNode(
        node_id=node_id,
        version="1",
        dependencies=(),
        required_columns=(),
        timeframe="M1",
        warmup_bars=0,
        availability="bar_close",
        validity="finite_after_warmup",
        outputs=tuple(OutputColumn(name, "float64", "price") for name in outputs),
        fit_scope="none",
        config={},
    )


# ---- declared layout equals built layout ----------------------------------------------------


def test_declared_layout_equals_the_built_matrix_in_order_and_dtype(
    cfg: DictConfig, default_build: pd.DataFrame
) -> None:
    nodes = registry_nodes(cfg.features)
    declared = [column for node in nodes for column in node.outputs]
    assert [column.name for column in declared] == list(default_build.columns)
    dtypes = {
        column.name: str(default_build[column.name].dtype)
        for column in declared
        if str(default_build[column.name].dtype) != column.dtype
    }
    assert dtypes == {}


def test_htf_structure_outputs_sit_where_the_builder_appends_them(
    default_build: pd.DataFrame,
) -> None:
    position = {name: index for index, name in enumerate(default_build.columns)}
    assert position["last_swing_high"] < position["M3_last_swing_high"]
    assert position["M3_bos_down"] < position["asian_high"]
    assert position["M3_dist_to_swing_high_atr"] < position["price_to_london_high_atr"]


def test_observation_columns_keep_the_declared_relative_order(
    cfg: DictConfig, default_build: pd.DataFrame
) -> None:
    # The checkpoint sequence schema records the observation columns in matrix order, so the
    # observation filter must not reorder them relative to the declaration.
    declared = [column.name for node in registry_nodes(cfg.features) for column in node.outputs]
    observed = list(select_obs_columns(default_build).columns)
    declared_in_observation = [name for name in declared if name in set(observed)]
    assert [name for name in observed if name in set(declared)] == declared_in_observation


def test_htf_structure_is_absent_when_the_structure_block_is_disabled(cfg: DictConfig) -> None:
    disabled = _with(cfg, {"features": {"structure": {"enabled": False}}})
    names = {column.name for node in registry_nodes(disabled.features) for column in node.outputs}
    structure_suffixes = (
        "_last_swing_high",
        "_last_swing_low",
        "_bos_up",
        "_bos_down",
        "_dist_to_swing_high_atr",
        "_dist_to_swing_low_atr",
    )
    assert not any(
        name.startswith(tuple(f"{tf}_" for tf in HTF)) and name.endswith(structure_suffixes)
        for name in names
    )
    assert not any(
        node.node_id.endswith(".htf_structure") for node in registry_nodes(disabled.features)
    )
    assert not any(
        node.node_id.endswith(".htf_structure_distance")
        for node in registry_nodes(disabled.features)
    )


def test_candidate_outputs_are_declared_and_built_for_two_candidates(cfg: DictConfig) -> None:
    two = _with(
        cfg,
        {
            "features": {
                "structure": {"enabled": True, "timeframes": ["H1"], "swing_candidate_count": 2}
            },
            "costs": {"point_size": 0.01},
        },
    )
    bars = _synthetic_m1()
    built = build_features(bars, cfg=two)
    declared = {
        column.name: column for node in registry_nodes(two.features) for column in node.outputs
    }
    candidates = [name for name in declared if "candidate" in name]
    assert len(candidates) == 2 * 2 * 4
    assert set(candidates) <= set(built.columns)
    assert {declared[name].units for name in candidates} == {"price", "epoch_ms", "bars"}
    for name in candidates:
        assert str(built[name].dtype) == declared[name].dtype, name


def test_first_confirmation_nulls_are_leading_and_every_later_value_is_finite(
    cfg: DictConfig,
) -> None:
    built = build_features(_synthetic_m1(), cfg=cfg)
    checked = 0
    for node in registry_nodes(cfg.features):
        if node.validity != "finite_after_first_confirmation":
            continue
        for column in node.outputs:
            series = built[column.name]
            valid = series.notna().to_numpy()
            if not valid.any():
                continue
            first = int(np.argmax(valid))
            assert valid[first:].all(), column.name
            assert not valid[:first].any(), column.name
            checked += 1
    assert checked > 0


# ---- layout guard ---------------------------------------------------------------------------


def test_layout_guard_accepts_declared_outputs_in_order_with_other_columns_between() -> None:
    nodes = [_node("a", ("x",)), _node("b", ("y",))]
    assert_output_layout(nodes, ["x", "opt_block", "y"])


def test_layout_guard_refuses_a_missing_declared_output() -> None:
    nodes = [_node("a", ("x", "y"))]
    with pytest.raises(OutputLayoutError, match="missing"):
        assert_output_layout(nodes, ["x"])


def test_layout_guard_refuses_declared_outputs_out_of_order() -> None:
    nodes = [_node("a", ("x",)), _node("b", ("y",))]
    with pytest.raises(OutputLayoutError, match="not after"):
        assert_output_layout(nodes, ["y", "x"])


def test_layout_guard_skips_outputs_the_build_could_not_produce() -> None:
    nodes = [_node("a", ("x",)), _node("b", ("volume_spike",))]
    assert_output_layout(nodes, ["x"], unavailable_outputs=("volume_spike",))


def test_build_without_activity_data_omits_volume_spike_and_still_passes_the_layout(
    cfg: DictConfig,
) -> None:
    bars = _synthetic_m1().drop(columns=["volume"])
    built = build_features(bars, cfg=cfg)
    assert "volume_spike" not in built.columns


# ---- logical content hash -------------------------------------------------------------------


def _frame() -> pd.DataFrame:
    index = pd.date_range("2025-01-06", periods=6, freq="min", tz="UTC")
    return pd.DataFrame(
        {"a": [1.0, np.nan, 3.0, -0.0, 5.0, 6.0], "b": [0.5, 0.25, 0.0, 1.0, 2.0, 3.0]},
        index=index,
    )


def test_logical_hash_is_stable_for_equal_content_and_canonicalizes_nan_and_negative_zero() -> None:
    frame = _frame()
    same = frame.copy()
    zero = frame.copy()
    zero.loc[zero.index[3], "a"] = 0.0
    assert feature_matrix_logical_hash(frame) == feature_matrix_logical_hash(same)
    assert feature_matrix_logical_hash(frame) == feature_matrix_logical_hash(zero)


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.assign(a=f["a"].fillna(9.0)),
        lambda f: f[["b", "a"]],
        lambda f: f.astype({"a": "float32"}),
        lambda f: f.rename(columns={"a": "c"}),
    ],
    ids=["values", "column_order", "dtype", "column_name"],
)
def test_logical_hash_changes_with_content(change: object) -> None:
    frame = _frame()
    assert feature_matrix_logical_hash(frame) != feature_matrix_logical_hash(change(frame))  # type: ignore[operator]


def test_storage_identity_can_differ_while_the_logical_content_is_equal(
    cfg: DictConfig,
) -> None:
    bars = _synthetic_m1(days=2)
    mask_all = pd.Series(True, index=bars.index)
    mask_half = mask_all.copy()
    mask_half.iloc[: len(bars) // 2] = False
    assert feature_cache_content_hash(cfg, bars, train_mask=mask_all) != feature_cache_content_hash(
        cfg, bars, train_mask=mask_half
    )
    frame = _frame()
    assert feature_matrix_logical_hash(frame) == feature_matrix_logical_hash(frame.copy())


def test_cache_hit_requires_the_logical_sidecar_to_match(tmp_path: Path, cfg: DictConfig) -> None:
    bars = _synthetic_m1(days=2)
    cache = tmp_path / "features.parquet"
    first = build_features(bars, cfg=cfg, cache_path=cache)
    sidecar = feature_cache_logical_path(cache)
    assert sidecar.read_text(encoding="utf-8").strip() == feature_matrix_logical_hash(first)

    # A damaged parquet under a valid storage key must not be returned.
    damaged = first.copy()
    damaged.iloc[0, 0] = 1.0e9
    damaged.to_parquet(cache)
    rebuilt = build_features(bars, cfg=cfg, cache_path=cache)
    pd.testing.assert_frame_equal(rebuilt, first)
    assert sidecar.read_text(encoding="utf-8").strip() == feature_matrix_logical_hash(rebuilt)

    # A missing sidecar is a miss, not a silent reuse.
    sidecar.unlink()
    again = build_features(bars, cfg=cfg, cache_path=cache)
    pd.testing.assert_frame_equal(again, first)
    assert sidecar.is_file()
