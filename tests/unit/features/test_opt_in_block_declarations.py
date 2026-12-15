"""Opt-in feature blocks are declared as causal nodes and match the built matrix (item 9).

The fixture builds the tracked example bars with every opt-in block enabled, a deterministic
secondary series for SMT, and two swing candidates. Every declared output must appear in the built
matrix with its declared dtype and in declaration order. A second build covers the reclaim PO3
lifecycle with the higher-timeframe reference mode, whose columns are only partly declared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from configuration.configuration_loader import load_config
from features import build_features
from features.pipeline.feature_graph import (
    UNITS,
    VALIDITY_POLICIES,
    FeatureGraph,
    FeatureNode,
    assert_output_layout,
)
from features.pipeline.feature_registry import registry_nodes
from features.pipeline.opt_in_nodes import (
    ENTRY_IDEA_NAMES,
    ENTRY_IDEA_TIMEFRAMES,
    Family,
    candidate_geometry_families,
    entry_idea_families,
    opt_in_timeframes,
)
from features.pipeline.opt_in_nodes import _policy as policy_of
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
OPT_IN_FEATURES: dict[str, Any] = {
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


def _example_bars() -> pd.DataFrame:
    frame = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(frame, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    bars: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    return bars


def _secondary(bars: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    wave = 1.0 + 0.0005 * np.sin(np.arange(len(bars)) / 37.0) + rng.normal(0, 1e-5, len(bars))
    secondary = bars.copy()
    for column in ("open", "high", "low", "close"):
        secondary[column] = secondary[column] * wave
    return secondary


def _with(cfg: DictConfig, features: dict[str, Any]) -> DictConfig:
    return OmegaConf.merge(cfg, OmegaConf.create({"features": features}))  # type: ignore[return-value]


def _node(nodes: list[FeatureNode], node_id: str) -> FeatureNode:
    matches = [node for node in nodes if node.node_id == node_id]
    assert len(matches) == 1, node_id
    return matches[0]


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    return load_config()


@pytest.fixture(scope="module")
def opt_in_cfg(cfg: DictConfig) -> DictConfig:
    return _with(cfg, OPT_IN_FEATURES)


@pytest.fixture(scope="module")
def opt_in_nodes(opt_in_cfg: DictConfig) -> list[FeatureNode]:
    return registry_nodes(opt_in_cfg.features, with_secondary=True)


@pytest.fixture(scope="module")
def opt_in_bars() -> pd.DataFrame:
    return _example_bars()


@pytest.fixture(scope="module")
def opt_in_build(opt_in_cfg: DictConfig, opt_in_bars: pd.DataFrame) -> pd.DataFrame:
    return build_features(opt_in_bars, secondary=_secondary(opt_in_bars), cfg=opt_in_cfg)


# ---- declared layout equals the built opt-in matrix -----------------------------------------


def test_declared_names_equal_the_built_opt_in_columns(
    opt_in_nodes: list[FeatureNode], opt_in_build: pd.DataFrame
) -> None:
    declared = [column.name for node in opt_in_nodes for column in node.outputs]
    assert len(declared) == len(set(declared))
    assert set(declared) == set(opt_in_build.columns)


def test_declared_layout_passes_the_ordered_layout_guard(
    opt_in_nodes: list[FeatureNode], opt_in_build: pd.DataFrame
) -> None:
    assert_output_layout(opt_in_nodes, list(opt_in_build.columns))


def test_declared_dtypes_equal_the_built_dtypes(
    opt_in_nodes: list[FeatureNode], opt_in_build: pd.DataFrame
) -> None:
    mismatched = {
        column.name: (column.dtype, str(opt_in_build[column.name].dtype))
        for node in opt_in_nodes
        for column in node.outputs
        if str(opt_in_build[column.name].dtype) != column.dtype
    }
    assert mismatched == {}


def test_opt_in_declarations_form_a_valid_graph_with_closed_vocabularies(
    opt_in_nodes: list[FeatureNode],
) -> None:
    FeatureGraph(opt_in_nodes)  # raises on duplicate ids, missing dependencies, cycles
    for node in opt_in_nodes:
        assert node.validity in VALIDITY_POLICIES, node.node_id
        for column in node.outputs:
            assert column.units in UNITS, (node.node_id, column.name)


def test_validity_policies_hold_on_the_built_opt_in_matrix(
    opt_in_nodes: list[FeatureNode], opt_in_build: pd.DataFrame
) -> None:
    """Warm-up, first-confirmation and prior-day nodes have only leading nulls.

    A column that is entirely null in the fixture is not exercised and is skipped. The short
    fixture leaves the long higher timeframes (H4, D1) mostly null, so their leading runs are
    not measured here. The ``null_when_inactive`` policy is a declared absence, so it is not
    checked against a run length.
    """
    checked = 0
    for node in opt_in_nodes:
        if node.node_id.split(".", 1)[1] not in OPT_IN_BLOCK_NAMES:
            continue  # default families keep the measured constants their own tests check
        if node.validity == "null_when_inactive":
            continue
        for column in node.outputs:
            series = opt_in_build[column.name]
            valid = series.notna().to_numpy()
            if not valid.any():
                continue
            first = int(np.argmax(valid))
            assert valid[first:].all(), (node.node_id, column.name, "null after first value")
            assert np.isfinite(series.to_numpy(dtype=float)[first:]).all(), column.name
            if node.validity == "finite_after_warmup":
                assert first <= node.warmup_bars, (node.node_id, column.name)
            checked += 1
    assert checked > 100


def test_constant_warmup_nodes_declare_at_least_the_measured_leading_run(
    opt_in_nodes: list[FeatureNode], opt_in_build: pd.DataFrame
) -> None:
    for node in opt_in_nodes:
        if node.validity != "finite_after_warmup" or node.timeframe != "M1" or not node.outputs:
            continue
        if node.node_id.split(".", 1)[1] not in OPT_IN_BLOCK_NAMES:
            continue
        leads = []
        for column in node.outputs:
            valid = opt_in_build[column.name].notna().to_numpy()
            if valid.any():
                leads.append(int(np.argmax(valid)))
        if leads:
            assert max(leads) <= node.warmup_bars, node.node_id


# ---- variants --------------------------------------------------------------------------------


def test_reclaim_variant_declares_its_matrix_exactly_in_order(
    cfg: DictConfig, opt_in_bars: pd.DataFrame
) -> None:
    variant = _with(
        cfg,
        {
            **OPT_IN_FEATURES,
            "po3_phase_mode": "reclaim_then_ifvg",
            "po3_reference_mode": "htf_confirmed",
        },
    )
    built = build_features(opt_in_bars, secondary=_secondary(opt_in_bars), cfg=variant)
    nodes = registry_nodes(variant.features, with_secondary=True)
    declared = [(column.name, column.dtype) for node in nodes for column in node.outputs]
    # The reclaim lifecycle and the htf_confirmed sweeps declare their own columns; the declared
    # names, their order and their dtypes equal the built matrix exactly.
    assert [name for name, _ in declared] == list(built.columns)
    assert_output_layout(nodes, list(built.columns))
    assert all(str(built[name].dtype) == dtype for name, dtype in declared)
    node_ids = {node.node_id for node in nodes}
    assert not {"M1.strategy_po3", "M1.strategy_po3_after_ifvg"} & node_ids
    assert "M1.strategy_po3_reclaim" in node_ids
    assert {
        f"{tf}.po3_mtf" for tf in ("M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
    } <= node_ids


OPT_IN_BLOCK_NAMES = {
    "smt",
    "po3_tag",
    "fvg_zone",
    "fvg_raw",
    "order_blocks",
    "po3_full",
    "pd_context",
    "pd_previous_day",
    "pd_previous_week",
    "pd_htf",
    "liquidity",
    "strategy_sweeps",
    "strategy_bos",
    "strategy_po3",
    "strategy_ifvg",
    "ifvg_mtf",
    "strategy_levels",
    "po3_mtf",
    "strategy_po3_after_ifvg",
    "ltf_bos",
    "ltf_bos_distance",
    "ltf_mss",
    "ltf_mss_distance",
    "session_windows",
    "session_prior_day",
    "session_prior_other",
    "previous_session",
    "decision_close",
    "trader_context",
    "candidate_geometry",
    "entry_ideas",
}


def test_default_declarations_gain_no_opt_in_node(cfg: DictConfig) -> None:
    blocks = {node.node_id.split(".", 1)[1] for node in registry_nodes(cfg.features)}
    assert not blocks & OPT_IN_BLOCK_NAMES


# ---- per-block gating -------------------------------------------------------------------------


def test_smt_m1_block_needs_a_secondary_series_and_its_timeframes_need_the_flag(
    cfg: DictConfig,
) -> None:
    assert not any(node.node_id.endswith(".smt") for node in registry_nodes(cfg.features))
    disabled_with_secondary = registry_nodes(cfg.features, with_secondary=True)
    assert not any(n.node_id.endswith(".smt") for n in disabled_with_secondary)
    enabled_no_secondary = registry_nodes(_with(cfg, {"smt": {"enabled": True}}).features)
    assert not any(n.node_id.endswith(".smt") for n in enabled_no_secondary)
    flagged = registry_nodes(_with(cfg, {"smt": {"enabled": True}}).features, with_secondary=True)
    smt_tfs = sorted(n.timeframe for n in flagged if n.node_id.endswith(".smt"))
    assert smt_tfs == sorted(["M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"])


def test_london_distance_is_declared_unless_the_pd_context_supplies_it(cfg: DictConfig) -> None:
    strategy_only = _with(cfg, {"include_strategy_state": True})
    pd_on = _with(cfg, {"include_pd_context": True})
    assert "M1.london_distance" in {n.node_id for n in registry_nodes(strategy_only.features)}
    assert "M1.london_distance" not in {n.node_id for n in registry_nodes(pd_on.features)}


def test_htf_confirmed_reference_mode_withholds_the_sweep_wick_columns(
    cfg: DictConfig,
) -> None:
    base = _with(cfg, {"include_strategy_state": True})
    htf = _with(cfg, {"include_strategy_state": True, "po3_reference_mode": "htf_confirmed"})
    base_names = {c.name for n in registry_nodes(base.features) for c in n.outputs}
    htf_names = {c.name for n in registry_nodes(htf.features) for c in n.outputs}
    assert {"sweep_high_wick", "sweep_low_wick"} <= base_names
    assert not {"sweep_high_wick", "sweep_low_wick"} & htf_names


def test_reclaim_phase_declares_its_own_po3_state_not_the_legacy_nodes(cfg: DictConfig) -> None:
    reclaim = _with(cfg, {"include_strategy_state": True, "po3_phase_mode": "reclaim_then_ifvg"})
    nodes = {node.node_id: node for node in registry_nodes(reclaim.features)}
    assert "M1.strategy_po3" not in nodes
    assert "M1.strategy_po3_after_ifvg" not in nodes
    assert "M1.strategy_ifvg" in nodes
    reclaim_state = nodes["M1.strategy_po3_reclaim"]
    assert len(reclaim_state.outputs) == 26
    assert reclaim_state.outputs[0].name == "po3_manipulation_active"
    assert reclaim_state.outputs[-1].name == "po3_sweep_conflict"


def test_htf_confirmed_sweeps_declare_their_reference_and_candidate_columns(
    cfg: DictConfig,
) -> None:
    for phase in ("legacy", "reclaim_then_ifvg"):
        variant = _with(
            cfg,
            {
                "include_strategy_state": True,
                "po3_reference_mode": "htf_confirmed",
                "po3_phase_mode": phase,
            },
        )
        sweeps = _node(registry_nodes(variant.features), "M1.strategy_sweeps")
        names = [column.name for column in sweeps.outputs]
        assert names[-8:] == [
            "sweep_high_ref_tf_code",
            "sweep_low_ref_tf_code",
            "sweep_high_pivot_time_ns",
            "sweep_low_pivot_time_ns",
            "sweep_high_confirmed_at_ns",
            "sweep_low_confirmed_at_ns",
            "sweep_high_candidate_count",
            "sweep_low_candidate_count",
        ]
        assert "sweep_high_wick" not in names


def test_session_vwap_is_declared_only_with_session_id_activity_and_the_flag(
    cfg: DictConfig,
) -> None:
    session = _with(cfg, {"include_session_ohlc": True, "vwap_session": True})
    plain = {n.node_id for n in registry_nodes(session.features)}
    assert "M1.vwap" not in plain and "M1.session_vwap" not in plain
    with_id = {n.node_id for n in registry_nodes(session.features, with_session_id=True)}
    assert "M1.vwap" in with_id and "M1.session_vwap" not in with_id
    both = {
        n.node_id
        for n in registry_nodes(session.features, with_session_id=True, with_activity=True)
    }
    assert "M1.session_vwap" in both
    flagged_off = _with(cfg, {"vwap_session": False})
    assert "M1.vwap" not in {
        n.node_id for n in registry_nodes(flagged_off.features, with_session_id=True)
    }


def test_session_vwap_distance_follows_the_stochastic_family_in_the_technical_block(
    cfg: DictConfig,
) -> None:
    nodes = registry_nodes(_with(cfg, {"vwap_session": True}).features, with_session_id=True)
    ids = [node.node_id for node in nodes]
    assert ids.index("M1.vwap") == ids.index("M1.stochastic") + 1
    assert _node(nodes, "M1.vwap").outputs[0].name == "vwap_dist"


def test_session_id_build_layout_equals_the_declared_layout(
    opt_in_cfg: DictConfig, opt_in_bars: pd.DataFrame
) -> None:
    bars = opt_in_bars.copy()
    bars["session_id"] = pd.factorize(pd.DatetimeIndex(bars.index).normalize())[0].astype(float)
    vwap_cfg = _with(opt_in_cfg, {"vwap_session": True})
    built = build_features(bars, secondary=_secondary(bars), cfg=vwap_cfg)
    nodes = registry_nodes(
        vwap_cfg.features, with_secondary=True, with_session_id=True, with_activity=True
    )
    declared = [(column.name, column.dtype) for node in nodes for column in node.outputs]
    assert [name for name, _ in declared] == list(built.columns)
    assert all(str(built[name].dtype) == dtype for name, dtype in declared)
    assert {"vwap_dist", "vwap"} <= set(built.columns)


def test_fvg_normalized_nodes_precede_the_raw_nodes_for_every_timeframe(
    cfg: DictConfig,
) -> None:
    nodes = registry_nodes(_with(cfg, {"include_fvg_ifvg": True}).features)
    order = [node.node_id for node in nodes if node.node_id.endswith((".fvg_zone", ".fvg_raw"))]
    zone = [i for i, nid in enumerate(order) if nid.endswith(".fvg_zone")]
    raw = [i for i, nid in enumerate(order) if nid.endswith(".fvg_raw")]
    assert len(zone) == len(raw) == 9
    assert max(zone) < min(raw)


def test_opt_in_timeframes_are_the_configured_timeframes_of_enabled_blocks(
    cfg: DictConfig,
) -> None:
    assert opt_in_timeframes(cfg.features) == set()
    enabled = _with(cfg, {"liquidity": {"enabled": True, "timeframes": ["H4"]}})
    assert opt_in_timeframes(enabled.features) == {"H4"}


# ---- block-level declaration helpers --------------------------------------------------------


def test_entry_idea_flags_cover_every_idea_timeframe_and_side() -> None:
    names = [family.name for family in entry_idea_families()]
    expected = {
        f"entry_idea_{idea}_{timeframe}_{side}"
        for idea in ENTRY_IDEA_NAMES
        for timeframe in ENTRY_IDEA_TIMEFRAMES
        for side in ("long", "short")
    }
    assert expected <= set(names)
    assert {"entry_idea_long_count", "entry_idea_short_count"} <= set(names)
    assert len(names) == len(set(names)) == 142


def test_candidate_geometry_tokens_follow_the_configured_levels() -> None:
    families = candidate_geometry_families((1.0, -0.5, 0.707))
    names = [family.name for family in families]
    assert "standard_deviation_level_neg_0_5_price" in names
    assert "standard_deviation_level_0_707_distance" in names
    # Base outputs first, then one price per level, then one distance per level.
    assert names[9:12] == [
        "standard_deviation_level_1_price",
        "standard_deviation_level_neg_0_5_price",
        "standard_deviation_level_0_707_price",
    ]
    assert len(families) == 9 + 2 * 3


def _fam(name: str, lead: str) -> Family:
    return Family(name, "flag", lead)


@pytest.mark.parametrize(
    ("leads", "primary", "expected"),
    [
        (["none", "none"], True, ("finite_after_warmup", 0)),
        (["const:20", "const:1"], True, ("finite_after_warmup", 20)),
        (["const:20"], False, ("finite_after_first_confirmation", 0)),
        (["data", "none"], True, ("finite_after_first_confirmation", 0)),
        (["prior", "prior"], True, ("finite_after_prior_day", 0)),
        (["prior", "none"], True, ("finite_after_first_confirmation", 0)),
        (["sparse", "data"], True, ("null_when_inactive", 0)),
    ],
)
def test_node_policy_follows_the_strongest_claim_its_outputs_support(
    leads: list[str], primary: bool, expected: tuple[str, int]
) -> None:
    families = [_fam(f"x{i}", lead) for i, lead in enumerate(leads)]
    assert policy_of(families, primary=primary) == expected
