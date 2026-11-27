"""Per-node reuse, bounded parallel execution and identity of the block nodes (CAUSAL-FEATURE-GRAPH items 3, 4, 11).

The block nodes are the per-timeframe opt-in blocks, the sweep and session-level blocks, the PD
distances, the M1 and higher-timeframe structure blocks and the NY session clock. A build must give
the same matrix with and without the node store, cold or warm, and with 1, 2 or 4 workers. A warm
store must reuse every block node; a change must recompute only the nodes whose inputs changed; a
damaged entry must never be read back.

The opt-in tests share one cold build of the store to keep the file within the local time budget.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features
from features.pipeline import feature_matrix_builder
from features.pipeline.block_node_store import BlockBuildReport, BlockJob, run_block_jobs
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
BLOCK_NAMES_ALWAYS_PRESENT = {"M1.structure", "M1.smt", "M1.ny_session"}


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


@pytest.fixture
def block_reports(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[BlockBuildReport]]:
    """Record the report of every block-runner call the builder makes."""
    reports: list[BlockBuildReport] = []

    def recording(
        jobs: list[BlockJob], **kwargs: object
    ) -> tuple[dict[str, pd.DataFrame], BlockBuildReport]:
        frames, report = run_block_jobs(jobs, **kwargs)  # type: ignore[arg-type]
        reports.append(report)
        return frames, report

    monkeypatch.setattr(feature_matrix_builder, "run_block_jobs", recording)
    yield reports


@pytest.fixture(scope="module")
def opt_in_cold(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pd.DataFrame, Path]:
    """Build the all-opt-in matrix once with an empty store; return the matrix and the store path."""
    store = tmp_path_factory.mktemp("opt_in_store")
    frame = _build(bars, _opt_in(cfg), secondary, store=store)
    return frame, store


@pytest.fixture(scope="module")
def default_reference(bars: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    return _build(bars, cfg, None, workers=1)


def _with(cfg: DictConfig, features: dict[str, object]) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create({"features": features}))  # type: ignore[return-value]


def _opt_in(cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create(OPT_IN))  # type: ignore[return-value]


def _computed(reports: list[BlockBuildReport]) -> set[str]:
    return set(itertools.chain.from_iterable(report.computed for report in reports))


def _reused(reports: list[BlockBuildReport]) -> set[str]:
    return set(itertools.chain.from_iterable(report.reused for report in reports))


def _build(
    bars: pd.DataFrame,
    cfg: DictConfig,
    secondary_bars: pd.DataFrame | None,
    *,
    store: Path | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    return build_features(
        bars,
        secondary=secondary_bars,
        cfg=cfg,
        node_store_dir=store,
        build_workers=workers,
    )


@pytest.mark.parametrize("workers", [2, 4])
def test_default_matrix_is_identical_for_several_workers(
    bars: pd.DataFrame, cfg: DictConfig, default_reference: pd.DataFrame, workers: int
) -> None:
    pooled = _build(bars, cfg, None, workers=workers)
    pd.testing.assert_frame_equal(pooled, default_reference, check_exact=True)


def test_opt_in_matrix_with_four_workers_equals_the_cold_store_build(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    opt_in_cold: tuple[pd.DataFrame, Path],
) -> None:
    reference, _store = opt_in_cold
    pooled = _build(bars, _opt_in(cfg), secondary, workers=4)
    pd.testing.assert_frame_equal(pooled, reference, check_exact=True)


@pytest.mark.parametrize("workers", [0, 5])
def test_workers_outside_the_bounded_pool_are_refused(
    bars: pd.DataFrame, cfg: DictConfig, workers: int
) -> None:
    with pytest.raises(ValueError, match="build_workers must be between 1 and 4"):
        _build(bars, cfg, None, workers=workers)
    with pytest.raises(ValueError, match="between 1 and 4"):
        run_block_jobs([], store=None, identity="", max_workers=workers)


def test_default_cold_and_warm_store_equal_the_reference(
    bars: pd.DataFrame, cfg: DictConfig, default_reference: pd.DataFrame, tmp_path: Path
) -> None:
    cold = _build(bars, cfg, None, store=tmp_path)
    warm = _build(bars, cfg, None, store=tmp_path)
    pd.testing.assert_frame_equal(cold, default_reference, check_exact=True)
    pd.testing.assert_frame_equal(warm, default_reference, check_exact=True)


def test_warm_store_reuses_every_block_node(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    opt_in_cold: tuple[pd.DataFrame, Path],
    block_reports: list[BlockBuildReport],
) -> None:
    reference, store = opt_in_cold
    block_reports.clear()
    warm = _build(bars, _opt_in(cfg), secondary, store=store)
    assert _computed(block_reports) == set()
    assert _reused(block_reports) >= BLOCK_NAMES_ALWAYS_PRESENT
    pd.testing.assert_frame_equal(warm, reference, check_exact=True)


def test_changed_entry_idea_recomputes_only_the_entry_idea_nodes(
    bars: pd.DataFrame,
    secondary: pd.DataFrame,
    cfg: DictConfig,
    opt_in_cold: tuple[pd.DataFrame, Path],
    block_reports: list[BlockBuildReport],
) -> None:
    _reference, store = opt_in_cold
    changed = _with(_opt_in(cfg), {"entry_ideas": {"retracement_low": 0.4}})
    block_reports.clear()
    _build(bars, changed, secondary, store=store)
    computed = _computed(block_reports)
    assert computed
    # The entry-idea flags stage reads the candidate geometry, so it is a dependent of the changed block.
    # A higher-timeframe entry block is joined onto the spine by its own align node, recomputed with it.
    entry_nodes = {name for name in computed if name.endswith(".entry_ideas")}
    joins = {name for name in computed if name.startswith("align.")}
    assert entry_nodes | joins | {"M1.entry_idea_flags"} == computed
    assert joins <= {f"align.{name.split('.')[0]}" for name in entry_nodes}
    assert "M1.entry_idea_flags" in computed
    assert "M1.structure" not in computed


def test_technical_change_recomputes_only_the_joins_and_normalization_that_read_it(
    bars: pd.DataFrame,
    cfg: DictConfig,
    tmp_path: Path,
    block_reports: list[BlockBuildReport],
) -> None:
    _build(bars, cfg, None, store=tmp_path)
    block_reports.clear()
    _build(bars, _with(cfg, {"rsi_period": 9}), None, store=tmp_path)
    computed = _computed(block_reports)
    # A technical frame reaches a block node only through the higher-timeframe joins and the
    # normalization of the matrix that read it. The structure and the other block nodes do not.
    assert computed
    assert all(name.startswith(("align.", "matrix.")) for name in computed)
    assert "M1.structure" in _reused(block_reports)


def test_damaged_block_entries_are_recomputed_not_read(
    bars: pd.DataFrame,
    cfg: DictConfig,
    default_reference: pd.DataFrame,
    tmp_path: Path,
    block_reports: list[BlockBuildReport],
) -> None:
    _build(bars, cfg, None, store=tmp_path)
    for sidecar in tmp_path.glob("*.logical"):
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    block_reports.clear()
    rebuilt = _build(bars, cfg, None, store=tmp_path)
    pd.testing.assert_frame_equal(rebuilt, default_reference, check_exact=True)
    assert _computed(block_reports) >= {"M1.structure"}
    assert _reused(block_reports) == set()
