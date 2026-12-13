"""Stage nodes: the inline builder stages keyed and reused like block nodes (CAUSAL-FEATURE-GRAPH items 3, 11).

The runner must return the batch output with or without a store, reuse a stage only when its sources,
parameters, code identity and cache version match, and refuse a misaligned output. The builder's stage
nodes must be read back warm, and a change to one stage's parameter must recompute that stage and
only the stages that read its output. The opt-in tests share one cold build to stay in the local
time budget.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features
from features.context.entry_ideas import build_entry_idea_features
from features.context.premium_discount import build_trader_context_features
from features.pipeline import feature_matrix_builder, po3_stage_nodes
from features.pipeline.block_node_store import BlockBuildReport, BlockJob, run_block_jobs
from features.pipeline.context_stage_nodes import (
    ENTRY_IDEA_INPUT_FRAGMENTS,
    STAGE_DECLARED_NODES,
    TRADER_INPUTS,
)
from features.pipeline.feature_cache_identity import table_logical_hash
from features.pipeline.feature_registry import registry_nodes
from features.pipeline.stage_nodes import StageRunner, select_columns
from features.pipeline.technical_node_store import NodeOutputStore
from features.technical.htf_sweeps import detect_confirmed_htf_sweeps
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
OPT_IN = {
    "features": {
        "include_po3": True,
        "include_fvg_ifvg": True,
        "include_po3_full": True,
        "include_strategy_state": True,
        "include_pd_context": True,
        "include_previous_session_pd": True,
        "include_session_ohlc": True,
        "smt": {"enabled": True},
        "liquidity": {"enabled": True},
        "order_blocks": {"enabled": True},
        "entry_ideas": {"enabled": True},
        "po3_state_mtf": {"enabled": True},
        "ifvg_mtf": {"enabled": True},
        "structure": {"swing_candidate_count": 2},
    }
}
# Stage nodes of the all-opt-in configuration that a cold build must compute.
OPT_IN_STAGE_NODES = {
    "M1.po3_tag",
    "M1.po3_full",
    "M1.pd_context",
    "M1.session",
    "M1.trader_context",
    "M1.ltf_structure",
    "M1.entry_idea_flags",
    "M1.strategy_sweeps",
    "M1.strategy_bos",
    "M1.strategy_ifvg",
    "M1.strategy_po3",
    "M1.strategy_levels",
    "M1.strategy_po3_after_ifvg",
    "M1.decision_close",
}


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


@pytest.fixture(scope="module")
def secondary(bars: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    other = bars.copy()
    wave = 1.0 + 0.0005 * np.sin(np.arange(len(bars)) / 37.0) + rng.normal(0, 1e-5, len(bars))
    for column in ["open", "high", "low", "close"]:
        other[column] = other[column] * wave
    return other


def _recording(reports: list[BlockBuildReport]) -> Callable[..., Any]:
    """Return a block runner that records the report of every call and otherwise runs the real one."""

    def recording(jobs: list[BlockJob], **kwargs: Any) -> tuple[dict[str, pd.DataFrame], Any]:
        frames, report = run_block_jobs(jobs, **kwargs)
        reports.append(report)
        return frames, report

    return recording


@pytest.fixture
def stage_reports(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[BlockBuildReport]]:
    reports: list[BlockBuildReport] = []
    monkeypatch.setattr(feature_matrix_builder, "run_block_jobs", _recording(reports))
    yield reports


def _computed(reports: list[BlockBuildReport]) -> set[str]:
    return set(itertools.chain.from_iterable(report.computed for report in reports))


def _reused(reports: list[BlockBuildReport]) -> set[str]:
    return set(itertools.chain.from_iterable(report.reused for report in reports))


def _opt_in(cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create(OPT_IN))  # type: ignore[return-value]


def _with(cfg: DictConfig, overrides: dict[str, Any]) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create(overrides))  # type: ignore[return-value]


def _build(
    bars: pd.DataFrame,
    cfg: DictConfig,
    secondary_bars: pd.DataFrame | None,
    store: Path | None = None,
) -> pd.DataFrame:
    return build_features(bars, secondary=secondary_bars, cfg=cfg, node_store_dir=store)


# ---- the runner -----------------------------------------------------------------------------------


def test_runner_without_store_returns_the_direct_computation() -> None:
    calls: list[int] = []

    def compute() -> pd.DataFrame:
        calls.append(1)
        return pd.DataFrame({"x": [1.0, 2.0]}, index=pd.RangeIndex(2))

    runner = StageRunner()
    out = runner.run("M1.toy", index=pd.RangeIndex(2), sources={}, params={}, compute=compute)
    assert calls == [1]
    assert list(out["x"]) == [1.0, 2.0]
    assert runner.computed == [] and runner.reused == []


def test_runner_reuses_identical_inputs_and_recomputes_changed_params(tmp_path: Path) -> None:
    index = pd.RangeIndex(4)
    source = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=index)
    calls: list[int] = []

    def compute_with(scale: float) -> Callable[[], pd.DataFrame]:
        def compute() -> pd.DataFrame:
            calls.append(1)
            return pd.DataFrame({"y": source["v"].to_numpy() * scale}, index=index)

        return compute

    store = NodeOutputStore(tmp_path)

    def run(scale: float, frame: pd.DataFrame = source) -> tuple[pd.DataFrame, StageRunner]:
        runner = StageRunner(store=store, identity="code-a")
        out = runner.run(
            "M1.toy",
            index=index,
            sources={"v": frame},
            params={"scale": scale},
            compute=compute_with(scale),
        )
        return out, runner

    first, first_runner = run(2.0)
    second, second_runner = run(2.0)
    changed, changed_runner = run(3.0)
    assert first_runner.computed == ["M1.toy"] and first_runner.reused == []
    assert second_runner.reused == ["M1.toy"] and second_runner.computed == []
    assert changed_runner.computed == ["M1.toy"]
    assert len(calls) == 2
    pd.testing.assert_frame_equal(second, first, check_exact=True)
    assert list(changed["y"]) == [3.0, 6.0, 9.0, 12.0]


def test_runner_recomputes_when_the_source_or_code_identity_changes(tmp_path: Path) -> None:
    index = pd.RangeIndex(2)
    store = NodeOutputStore(tmp_path)
    frame = pd.DataFrame({"v": [1.0, 2.0]}, index=index)

    def compute() -> pd.DataFrame:
        return pd.DataFrame({"y": [5.0, 6.0]}, index=index)

    StageRunner(store=store, identity="code-a").run(
        "M1.toy", index=index, sources={"v": frame}, params={}, compute=compute
    )
    other_source = StageRunner(store=store, identity="code-a")
    other_source.run(
        "M1.toy",
        index=index,
        sources={"v": frame + 1.0},
        params={},
        compute=compute,
    )
    other_code = StageRunner(store=store, identity="code-b")
    other_code.run("M1.toy", index=index, sources={"v": frame}, params={}, compute=compute)
    assert other_source.computed == ["M1.toy"]
    assert other_code.computed == ["M1.toy"]


def test_runner_refuses_an_output_not_aligned_to_its_index(tmp_path: Path) -> None:
    index = pd.RangeIndex(2)
    runner = StageRunner(store=NodeOutputStore(tmp_path), identity="code-a")

    def misaligned() -> pd.DataFrame:
        return pd.DataFrame({"y": [1.0, 2.0, 3.0]})

    with pytest.raises(ValueError, match="not aligned"):
        runner.run("M1.toy", index=index, sources={}, params={}, compute=misaligned)


def test_stage_declarations_name_registry_nodes() -> None:
    # Some nodes are declared only under one switch (the London distance when PD context is off, the
    # LTF BOS when strategy state is off), so the declarations of three configurations are read.
    cfg_opt = _opt_in(load_config())
    variants = (
        cfg_opt,
        _with(cfg_opt, {"features": {"include_pd_context": False}}),
        _with(cfg_opt, {"features": {"include_strategy_state": False}}),
    )
    declared = {
        node.node_id
        for config in variants
        for node in registry_nodes(
            config.features, with_secondary=True, with_session_id=False, with_activity=True
        )
    }
    for nodes in STAGE_DECLARED_NODES.values():
        for node_id in nodes:
            assert node_id in declared, node_id


# ---- the narrowed inputs of the stages read the same columns as the full frame --------------------


def test_narrowed_inputs_give_the_full_frame_outputs(
    bars: pd.DataFrame, secondary: pd.DataFrame, cfg: DictConfig
) -> None:
    matrix = _build(bars, _opt_in(cfg), secondary)
    names = [
        column
        for column in matrix.columns
        if any(fragment in str(column) for fragment in ENTRY_IDEA_INPUT_FRAGMENTS)
    ]
    full = build_entry_idea_features(matrix)
    narrowed = build_entry_idea_features(select_columns(matrix, names))
    pd.testing.assert_frame_equal(narrowed, full, check_exact=True)
    trader_full = build_trader_context_features(matrix)
    trader_narrow = build_trader_context_features(select_columns(matrix, TRADER_INPUTS))
    pd.testing.assert_frame_equal(trader_narrow, trader_full, check_exact=True)


# ---- the builder: cold, warm and one stage changed ------------------------------------------------


@pytest.fixture(scope="module")
def cold_store(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, pd.DataFrame, list[BlockBuildReport]]:
    reports: list[BlockBuildReport] = []
    store = tmp_path_factory.mktemp("stage_store")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(feature_matrix_builder, "run_block_jobs", _recording(reports))
        frame = _build(bars, _opt_in(cfg), secondary, store)
    return store, frame, reports


def test_cold_build_computes_every_stage_node(
    cold_store: tuple[Path, pd.DataFrame, list[BlockBuildReport]],
) -> None:
    _store, _frame, reports = cold_store
    computed = _computed(reports)
    assert computed >= OPT_IN_STAGE_NODES
    assert any(name.endswith(".po3_mtf") for name in computed)
    assert any(name.endswith(".htf_structure_distance") for name in computed)


def test_warm_store_reads_every_stage_node_back(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    cold_store: tuple[Path, pd.DataFrame, list[BlockBuildReport]],
    stage_reports: list[BlockBuildReport],
) -> None:
    store, reference, _cold = cold_store
    warm = _build(bars, _opt_in(cfg), secondary, store)
    assert _computed(stage_reports) == set()
    assert _reused(stage_reports) >= OPT_IN_STAGE_NODES
    pd.testing.assert_frame_equal(warm, reference, check_exact=True)


def test_changed_po3_htf_recomputes_only_the_po3_full_node(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    cold_store: tuple[Path, pd.DataFrame, list[BlockBuildReport]],
    stage_reports: list[BlockBuildReport],
) -> None:
    store, _reference, _cold = cold_store
    changed_cfg = _with(_opt_in(cfg), {"features": {"po3_htf": "H1"}})
    changed = _build(bars, changed_cfg, secondary, store)
    assert _computed(stage_reports) == {"M1.po3_full"}
    assert OPT_IN_STAGE_NODES - {"M1.po3_full"} <= _reused(stage_reports)
    batch = _build(bars, changed_cfg, secondary, None)
    pd.testing.assert_frame_equal(changed, batch, check_exact=True)


def test_changed_ifvg_parameter_recomputes_its_stage_and_only_its_dependents(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    cold_store: tuple[Path, pd.DataFrame, list[BlockBuildReport]],
    stage_reports: list[BlockBuildReport],
) -> None:
    store, _reference, _cold = cold_store
    changed_cfg = _with(_opt_in(cfg), {"strategy": {"ifvg": {"require_opposing_fvg": True}}})
    _build(bars, changed_cfg, secondary, store)
    computed = _computed(stage_reports)
    assert "M1.strategy_ifvg" in computed
    # Stages that read neither the IFVG zones nor the PO3 state are not recomputed.
    untouched = {
        "M1.po3_tag",
        "M1.po3_full",
        "M1.pd_context",
        "M1.session",
        "M1.strategy_sweeps",
        "M1.strategy_bos",
        "M1.decision_close",
    }
    assert not (computed & untouched)
    dependents = {
        "M1.strategy_po3",
        "M1.strategy_po3_after_ifvg",
        "M1.strategy_levels",
        "M1.trader_context",
        "M1.entry_idea_flags",
    }
    # A higher-timeframe join is a node too: it is recomputed only with the stage it aligns.
    joins = {name for name in computed if name.startswith("align.")}
    assert computed - {"M1.strategy_ifvg"} - joins <= dependents | {
        name for name in computed if name.endswith(".po3_mtf")
    } | {name for name in computed if name.endswith(".entry_ideas")}
    stage_timeframes = {name.split(".")[0] for name in computed - joins}
    assert joins <= {f"align.{timeframe}" for timeframe in stage_timeframes}


# ---- the htf_confirmed sweep audit as a sidecar node (CAUSAL-FEATURE-GRAPH item 3b) ----------------


def _audit_table(index: pd.DatetimeIndex, rows: int) -> pd.DataFrame:
    """Return a row table shaped like the htf sweep audit: timestamps, text, floats and flags."""
    return pd.DataFrame(
        {
            "sweep_time": index[:rows],
            "side": ["high"] * rows,
            "reference_timeframe": ["M5"] * rows,
            "reference_price": np.arange(rows, dtype=float) + 0.5,
            "pivot_time": index[:rows],
            "confirmed_at": index[:rows],
            "overshoot": np.arange(rows, dtype=float) * -0.0,
            "eligible": [True] * rows,
            "selected": [False] * rows,
        }
    )


def _must_not_run() -> pd.DataFrame:
    """Fail if a node that the store should provide is computed again."""
    raise AssertionError("a stored node was computed")


def test_sidecar_without_store_returns_the_direct_computation() -> None:
    runner = StageRunner()
    out = runner.run_sidecar(
        "M1.toy_sidecar", sources={}, params={}, compute=lambda: pd.DataFrame({"x": [1.0, 2.0]})
    )
    assert list(out["x"]) == [1.0, 2.0]
    assert runner.computed == [] and runner.reused == []


def test_sidecar_keeps_its_own_length_and_dtypes_and_is_reused_by_its_key(tmp_path: Path) -> None:
    index = pd.date_range("2025-01-02 00:00", periods=20, freq="min", tz="UTC")
    source = pd.DataFrame({"close": np.arange(20.0)}, index=index)
    audit = _audit_table(index, rows=3)
    store = NodeOutputStore(tmp_path)
    first = StageRunner(store=store, identity="code-a")
    computed = first.run_sidecar(
        "M1.toy_audit", sources={"bars": source}, params={"tf": "M5"}, compute=lambda: audit
    )
    second = StageRunner(store=store, identity="code-a")
    reused = second.run_sidecar(
        "M1.toy_audit", sources={"bars": source}, params={"tf": "M5"}, compute=_must_not_run
    )
    assert first.computed == ["M1.toy_audit"] and second.reused == ["M1.toy_audit"]
    assert len(reused) == 3 and len(reused) != len(source)
    assert reused.dtypes.to_dict() == audit.dtypes.to_dict()
    pd.testing.assert_frame_equal(reused, computed, check_exact=True)
    assert table_logical_hash(reused) == table_logical_hash(audit)


def test_sidecar_empty_table_round_trips_its_dtypes(tmp_path: Path) -> None:
    index = pd.date_range("2025-01-02 00:00", periods=5, freq="min", tz="UTC")
    empty = _audit_table(index, rows=0)
    store = NodeOutputStore(tmp_path)
    StageRunner(store=store, identity="code-a").run_sidecar(
        "M1.toy_audit",
        sources={"bars": pd.DataFrame(index=index)},
        params={},
        compute=lambda: empty,
    )
    warm = StageRunner(store=store, identity="code-a")
    out = warm.run_sidecar(
        "M1.toy_audit",
        sources={"bars": pd.DataFrame(index=index)},
        params={},
        compute=_must_not_run,
    )
    assert warm.reused == ["M1.toy_audit"]
    assert len(out) == 0 and out.dtypes.to_dict() == empty.dtypes.to_dict()


def test_sidecar_changed_params_or_damaged_entry_is_recomputed(tmp_path: Path) -> None:
    index = pd.date_range("2025-01-02 00:00", periods=8, freq="min", tz="UTC")
    source = pd.DataFrame({"close": np.arange(8.0)}, index=index)
    store = NodeOutputStore(tmp_path)
    StageRunner(store=store, identity="code-a").run_sidecar(
        "M1.toy_audit",
        sources={"bars": source},
        params={"tf": "M5"},
        compute=lambda: _audit_table(index, 2),
    )
    changed = StageRunner(store=store, identity="code-a")
    changed.run_sidecar(
        "M1.toy_audit",
        sources={"bars": source},
        params={"tf": "M15"},
        compute=lambda: _audit_table(index, 2),
    )
    assert changed.computed == ["M1.toy_audit"]
    for parquet in tmp_path.glob("*.parquet"):
        parquet.write_bytes(b"damaged")
    damaged = StageRunner(store=store, identity="code-a")
    out = damaged.run_sidecar(
        "M1.toy_audit",
        sources={"bars": source},
        params={"tf": "M5"},
        compute=lambda: _audit_table(index, 2),
    )
    assert damaged.computed == ["M1.toy_audit"] and damaged.reused == []
    assert len(out) == 2


def test_table_logical_hash_covers_length_dtype_and_canonical_zero(tmp_path: Path) -> None:
    base = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    assert table_logical_hash(base) == table_logical_hash(base.copy())
    assert table_logical_hash(base) != table_logical_hash(base.iloc[:1])
    assert table_logical_hash(base) != table_logical_hash(
        base.assign(a=base["a"].astype("float32"))
    )
    assert table_logical_hash(base.assign(b=["x", "z"])) != table_logical_hash(base)
    assert table_logical_hash(pd.DataFrame({"a": [-0.0]})) == table_logical_hash(
        pd.DataFrame({"a": [0.0]})
    )


def test_htf_sweep_nodes_equal_the_batch_detector_cold_and_warm(
    bars: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeframes = ("M5", "M15", "H1")
    batch_features, batch_audit = detect_confirmed_htf_sweeps(
        bars, timeframes=timeframes, return_audit=True
    )
    calls: list[int] = []
    real = detect_confirmed_htf_sweeps

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(po3_stage_nodes, "detect_confirmed_htf_sweeps", counting)
    direct_features, direct_audit = po3_stage_nodes.htf_sweep_nodes(
        bars, timeframes, stages=StageRunner()
    )
    assert len(calls) == 1
    pd.testing.assert_frame_equal(direct_features, batch_features, check_exact=True)
    pd.testing.assert_frame_equal(direct_audit, batch_audit, check_exact=True)

    store = NodeOutputStore(tmp_path)
    cold = StageRunner(store=store, identity="code-a")
    cold_features, cold_audit = po3_stage_nodes.htf_sweep_nodes(bars, timeframes, stages=cold)
    assert cold.computed == ["M1.strategy_sweeps", "M1.strategy_htf_sweep_audit"]
    warm = StageRunner(store=store, identity="code-a")
    calls.clear()
    warm_features, warm_audit = po3_stage_nodes.htf_sweep_nodes(bars, timeframes, stages=warm)
    assert calls == []
    assert warm.computed == [] and warm.reused == [
        "M1.strategy_sweeps",
        "M1.strategy_htf_sweep_audit",
    ]
    pd.testing.assert_frame_equal(cold_features, batch_features, check_exact=True)
    pd.testing.assert_frame_equal(warm_features, batch_features, check_exact=True)
    pd.testing.assert_frame_equal(cold_audit, batch_audit, check_exact=True)
    pd.testing.assert_frame_equal(warm_audit, batch_audit, check_exact=True)
    assert len(warm_audit) != len(bars)


def test_htf_sweep_audit_is_recomputed_when_its_timeframes_change(
    bars: pd.DataFrame, tmp_path: Path
) -> None:
    store = NodeOutputStore(tmp_path)
    po3_stage_nodes.htf_sweep_nodes(
        bars, ("M5", "M15", "H1"), stages=StageRunner(store=store, identity="code-a")
    )
    changed = StageRunner(store=store, identity="code-a")
    po3_stage_nodes.htf_sweep_nodes(bars, ("M5", "H1"), stages=changed)
    assert changed.computed == ["M1.strategy_sweeps", "M1.strategy_htf_sweep_audit"]
