"""Separate, overlapping trading idea features and causal swing retracements."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from decisioning.trade_setup import (
    TRADE_SETUP_DIRECTIONS,
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
)
from features.context.entry_ideas import (
    build_entry_idea_features,
    entry_idea_context,
    setup_zone_bounds,
    zone_contexts,
)
from features.context.swing_retracement import (
    SWING_LEVELS,
    build_swing_retracement_features,
    level_token,
)
from features.pipeline.schema import select_obs_columns
from features.technical.structure import structure_levels
from simulation.environment.market_view import FeatureRow


def _bars(closes: list[float]) -> pd.DataFrame:
    close = np.asarray(closes, dtype=float)
    index = pd.date_range("2025-01-06 16:30", periods=len(close), freq="1min")
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
        },
        index=index,
    )


def test_entry_ideas_are_multi_hot_and_keep_source_timeframes() -> None:
    source = pd.DataFrame(
        {
            "M5_po3_distribution": [1.0],
            "M5_po3_distribution_direction": [1.0],
            "M5_po3_distribution_after_ifvg": [1.0],
            "M5_ifvg_bull_active": [1.0],
            "M5_ob_bull_retest": [1.0],
            "M15_fvg_retest_bull": [1.0],
            "H1_standard_deviation_entry_long": [1.0],
        }
    )

    ideas = build_entry_idea_features(source)
    context = entry_idea_context(pd.concat([source, ideas], axis=1).iloc[0], 1)
    model_features = select_obs_columns(ideas)

    assert ideas.loc[0, "entry_idea_long_count"] == 4.0
    assert ideas.loc[0, "entry_idea_overlap_long"] == 1.0
    assert set(ideas.columns).issubset(model_features.columns)
    assert context["ideas"] == ["po3", "order_block", "standard_deviation", "fvg_retest"]
    assert context["timeframes"] == {
        "po3": ["M5"],
        "order_block": ["M5"],
        "standard_deviation": ["H1"],
        "fvg_retest": ["M15"],
    }
    assert context["gap_reactions"] == {"FVG": ["M15"]}


@pytest.mark.parametrize("timeframe", TRADE_SETUP_TIMEFRAMES)
@pytest.mark.parametrize("direction", TRADE_SETUP_DIRECTIONS)
def test_standard_deviation_projection_covers_timeframe_and_direction(
    timeframe: str, direction: int
) -> None:
    side = "long" if direction == 1 else "short"
    prefix = "" if timeframe == "M1" else f"{timeframe}_"
    source = pd.DataFrame({f"{prefix}standard_deviation_entry_{side}": [1.0]})

    ideas = build_entry_idea_features(source)

    target = f"entry_idea_standard_deviation_{timeframe}_{side}"
    assert ideas.loc[0, target] == 1.0
    for candidate_timeframe in TRADE_SETUP_TIMEFRAMES:
        for candidate_side in ("long", "short"):
            column = f"entry_idea_standard_deviation_{candidate_timeframe}_{candidate_side}"
            assert ideas.loc[0, column] == float(column == target)


@pytest.mark.parametrize("idea", ("po3", "ifvg_retest", "ifvg_unretested"))
@pytest.mark.parametrize("direction", TRADE_SETUP_DIRECTIONS)
def test_selected_m1_setup_projections_keep_exact_family_and_direction(
    idea: str, direction: int
) -> None:
    side = "long" if direction == 1 else "short"
    source_side = "bull" if side == "long" else "bear"
    if idea == "po3":
        source = pd.DataFrame(
            {
                "po3_distribution": [1.0],
                "po3_distribution_direction": [float(direction)],
                "po3_distribution_after_ifvg": [1.0],
                "ifvg_bull_active": [float(side == "long")],
                "ifvg_bear_active": [float(side == "short")],
            }
        )
    elif idea == "ifvg_retest":
        source = pd.DataFrame({f"ifvg_retest_{source_side}": [1.0]})
    else:
        source = pd.DataFrame({f"ifvg_{source_side}_confirmed": [1.0]})

    ideas = build_entry_idea_features(source)

    target = f"entry_idea_{idea}_M1_{side}"
    candidate_columns = [
        f"entry_idea_{candidate_idea}_M1_{candidate_side}"
        for candidate_idea in TRADE_SETUP_IDEAS
        for candidate_side in ("long", "short")
    ]
    assert ideas.loc[0, target] == 1.0
    candidate_values = ideas[candidate_columns].to_numpy(dtype=np.float64)[0]
    assert np.count_nonzero(candidate_values) == 1


def test_gap_reaction_context_keeps_fvg_and_ifvg_distinct() -> None:
    row = pd.Series(
        {
            "entry_idea_fvg_retest_long": 1.0,
            "M3_fvg_retest_bull": 1.0,
            "H1_ifvg_retest_bull": 1.0,
        }
    )

    context = entry_idea_context(row, 1)

    assert context["ideas"] == ["fvg_retest"]
    assert context["gap_reactions"] == {"FVG": ["M3"], "IFVG": ["H1"]}


def test_ifvg_confirmation_timeframe_is_preserved_for_unretested_context() -> None:
    row = {
        "entry_idea_ifvg_unretested_long": 1.0,
        "ifvg_bull_confirmed": 1.0,
        "ifvg_bull_confirmation_tf_code": 15.0,
    }

    context = entry_idea_context(row, 1)

    assert context["ideas"] == ["ifvg_unretested"]
    assert context["timeframes"] == {"ifvg_unretested": ["M15"]}
    assert context["gap_reactions"] == {"IFVG": ["M15"]}


def test_ifvg_confirmation_codes_route_bare_confirmation_to_its_timeframe() -> None:
    features = pd.DataFrame(
        {
            "ifvg_bull_confirmed": [1.0],
            "ifvg_bull_confirmation_tf_code": [5.0],
        },
        index=pd.RangeIndex(1),
    )

    ideas = build_entry_idea_features(features)
    context = entry_idea_context(
        {
            "entry_idea_ifvg_unretested_long": 1.0,
            "ifvg_bull_confirmed": 1.0,
            "ifvg_bull_confirmation_tf_code": 5.0,
        },
        1,
    )

    assert ideas.loc[0, "entry_idea_ifvg_unretested_M5_long"] == 1.0
    assert ideas.loc[0, "entry_idea_ifvg_unretested_M1_long"] == 0.0
    assert context["timeframes"]["ifvg_unretested"] == ["M5"]
    assert context["gap_reactions"]["IFVG"] == ["M5"]


def test_invalid_ifvg_confirmation_code_falls_back_to_m1_eligibility() -> None:
    source = pd.DataFrame(
        {
            "ifvg_bull_confirmed": [1.0],
            "ifvg_bull_confirmation_tf_code": ["unavailable"],
        }
    )

    ideas = build_entry_idea_features(source)
    context = entry_idea_context(
        {
            "entry_idea_ifvg_unretested_long": ideas.loc[0, "entry_idea_ifvg_unretested_long"],
            "ifvg_bull_confirmed": 1.0,
            "ifvg_bull_confirmation_tf_code": "unavailable",
        },
        1,
    )

    assert ideas.loc[0, "entry_idea_ifvg_unretested_M1_long"] == 1.0
    assert ideas.loc[0, "entry_idea_ifvg_unretested_M5_long"] == 0.0
    assert context["timeframes"]["ifvg_unretested"] == ["M1"]
    assert context["gap_reactions"]["IFVG"] == ["M1"]


def test_invalid_retest_source_values_do_not_create_eligibility_masks() -> None:
    source = pd.DataFrame(
        {
            "M5_fvg_retest_bull": ["invalid"],
            "M5_ifvg_retest_bull": [np.nan],
            "M5_ifvg_bull_confirmed": [-1.0],
        }
    )

    ideas = build_entry_idea_features(source)

    assert ideas.loc[0, "entry_idea_fvg_retest_long"] == 0.0
    assert ideas.loc[0, "entry_idea_ifvg_retest_long"] == 0.0
    assert ideas.loc[0, "entry_idea_ifvg_unretested_long"] == 0.0
    assert ideas.loc[0, "entry_idea_long_count"] == 0.0


def test_po3_idea_requires_matching_same_timeframe_distribution_and_live_ifvg() -> None:
    features = pd.DataFrame(
        {
            "M5_po3_distribution": [1.0, 1.0],
            "M5_po3_distribution_direction": [1.0, -1.0],
            "M5_po3_distribution_after_ifvg": [1.0, 1.0],
            "M5_ifvg_bull_active": [1.0, 1.0],
            "M5_ifvg_bear_active": [1.0, 1.0],
        }
    )

    ideas = build_entry_idea_features(features)

    assert ideas["entry_idea_po3_M5_long"].tolist() == [1.0, 0.0]
    assert ideas["entry_idea_po3_M5_short"].tolist() == [0.0, 1.0]


def test_po3_direction_only_legacy_state_keeps_matching_live_ifvg_eligible() -> None:
    features = pd.DataFrame(
        {
            "M5_po3_distribution_direction": [1.0],
            "M5_po3_distribution_after_ifvg": [1.0],
            "M5_ifvg_bull_active": [1.0],
        }
    )

    ideas = build_entry_idea_features(features)

    assert ideas.loc[0, "entry_idea_po3_M5_long"] == 1.0
    assert ideas.loc[0, "entry_idea_po3_M5_short"] == 0.0


def test_entry_context_rejects_nontrade_direction_and_ignores_malformed_zones() -> None:
    empty = entry_idea_context({"entry_idea_fvg_retest_long": 1.0}, 0, include_zones=True)
    assert empty == {
        "ideas": [],
        "timeframes": {},
        "stop_timeframe_floor": "M1",
        "standard_deviation_timeframes": [],
        "gap_reactions": {},
        "zones": [],
    }

    malformed = {
        "entry_idea_fvg_retest_long": 1.0,
        "M5_fvg_retest_bull": 1.0,
        "M5_fvg_bull_active": 1.0,
        "M5_fvg_bull_low": [101.0, float("nan")],
        "M5_fvg_bull_high": [100.0, 102.0],
    }
    context = entry_idea_context(malformed, 1, include_zones=True)

    assert context["ideas"] == ["fvg_retest"]
    assert context["zones"] == []


def test_entry_context_keeps_each_valid_vector_zone_for_plotting() -> None:
    row = {
        "entry_idea_fvg_retest_long": 1.0,
        "M5_fvg_retest_bull": 1.0,
        "M5_fvg_bull_active": 1.0,
        "M5_fvg_bull_low": np.array([100.0, 102.0]),
        "M5_fvg_bull_high": np.array([101.0, 103.0]),
    }

    context = entry_idea_context(row, 1, include_zones=True)

    assert [(zone["low"], zone["high"]) for zone in context["zones"]] == [
        (100.0, 101.0),
        (102.0, 103.0),
    ]


def test_entry_ideas_handle_duplicate_input_columns_and_keep_overlapping_contexts() -> None:
    # Feature blocks can contain repeated labels after concatenation. Selecting
    # such a label by name returns a DataFrame, so consume source columns by
    # position and preserve every active idea.
    source = pd.DataFrame(
        [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        columns=[
            "M5_po3_distribution",
            "M5_po3_distribution_direction",
            "M5_po3_distribution_direction",
            "M5_po3_distribution_after_ifvg",
            "M5_ifvg_bull_active",
            "M5_ob_bull_retest",
            "M5_ob_bull_retest",
            "M15_fvg_retest_bull",
        ],
    )

    ideas = build_entry_idea_features(source)
    context = entry_idea_context(pd.concat([source, ideas], axis=1).iloc[0], 1)

    assert ideas.loc[0, "entry_idea_long_count"] == 3.0
    assert ideas.loc[0, "entry_idea_overlap_long"] == 1.0
    assert context["ideas"] == ["po3", "order_block", "fvg_retest"]
    assert context["timeframes"] == {
        "po3": ["M5"],
        "order_block": ["M5"],
        "fvg_retest": ["M15"],
    }


def test_entry_idea_context_matches_zero_copy_feature_row() -> None:
    values = {
        "entry_idea_fvg_retest_long": 1.0,
        "M5_fvg_retest_bull": 1.0,
        "M5_fvg_bull_active": 1.0,
        "M5_fvg_bull_low": 100.0,
        "M5_fvg_bull_high": 101.0,
        "M15_ifvg_retest_bull": 1.0,
        "M15_ifvg_bull_active": 1.0,
        "M15_ifvg_bull_low": 102.0,
        "M15_ifvg_bull_high": 103.0,
    }
    columns = list(values)
    feature_row = FeatureRow(
        np.asarray(list(values.values()), dtype=np.float64),
        {name: position for position, name in enumerate(columns)},
    )

    expected = entry_idea_context(pd.Series(values), 1, include_zones=True)
    actual = entry_idea_context(feature_row, 1, include_zones=True)

    assert actual == expected


def test_po3_context_records_only_the_ifvg_used_for_distribution() -> None:
    row = pd.Series(
        {
            "entry_idea_po3_long": 1.0,
            "M5_po3_distribution": 1.0,
            "M5_po3_distribution_direction": 1.0,
            "M5_po3_distribution_after_ifvg": 1.0,
            "M5_ifvg_bull_active": 1.0,
            "po3_ifvg_confirmation_tf_code": 15.0,
            "po3_ifvg_low": 100.0,
            "po3_ifvg_high": 101.0,
            "po3_ifvg_time_ns": 1_735_000_000_000_000_000,
            "po3_ifvg_fvg_origin_time_ns": 1_734_999_000_000_000_000,
            "M5_fvg_bull_active": 1.0,
            "M5_fvg_bull_low": 98.0,
            "M5_fvg_bull_high": 99.0,
        }
    )

    context = entry_idea_context(row, 1, include_zones=True)

    assert context["ideas"] == ["po3"]
    assert context["zones"] == [
        {
            "idea": "po3",
            "family": "fvg",
            "timeframe": "M15",
            "side": "bull",
            "low": 100.0,
            "high": 101.0,
            "start_time_ns": 1_734_999_000_000_000_000,
        },
        {
            "idea": "po3",
            "family": "ifvg",
            "timeframe": "M15",
            "side": "bull",
            "low": 100.0,
            "high": 101.0,
            "start_time_ns": 1_735_000_000_000_000_000,
        },
    ]


def test_po3_context_falls_back_to_active_zones_when_confirmation_metadata_is_bad() -> None:
    row = {
        "entry_idea_po3_long": 1.0,
        "M5_po3_distribution": 1.0,
        "M5_po3_distribution_direction": 1.0,
        "M5_po3_distribution_after_ifvg": 1.0,
        "M5_ifvg_bull_active": 1.0,
        "po3_ifvg_confirmation_tf_code": "invalid",
        "M5_fvg_bull_active": 1.0,
        "M5_fvg_bull_low": [98.0, "bad"],
        "M5_fvg_bull_high": [99.0, 101.0],
        "M5_ifvg_bull_low": [98.5],
        "M5_ifvg_bull_high": [99.5],
    }

    context = entry_idea_context(row, 1, include_zones=True)

    assert context["timeframes"]["po3"] == ["M5"]
    assert [(zone["family"], zone["low"], zone["high"]) for zone in context["zones"]] == [
        ("fvg", 98.0, 99.0),
        ("ifvg", 98.5, 99.5),
    ]


def test_fvg_retest_context_records_only_its_active_fvg_for_plot_controls() -> None:
    row = pd.Series(
        {
            "entry_idea_fvg_retest_long": 1.0,
            "M5_fvg_retest_bull": 1.0,
            "M5_fvg_bull_active": 1.0,
            "M5_fvg_bull_low": 100.0,
            "M5_fvg_bull_high": 101.0,
            "M5_ifvg_bull_active": 1.0,
            "M5_ifvg_bull_low": 102.0,
            "M5_ifvg_bull_high": 103.0,
        }
    )

    context = entry_idea_context(row, 1, include_zones=True)

    assert context["ideas"] == ["fvg_retest"]
    assert [zone["family"] for zone in context["zones"]] == ["fvg"]
    assert [(zone["low"], zone["high"]) for zone in context["zones"]] == [(100.0, 101.0)]


@pytest.mark.parametrize(
    ("closes", "side"),
    [
        ([1, 2, 3, 2, 1, 2, 3, 4, 2.2], "long"),
        ([4, 3, 2, 3, 4, 3, 2, 1, 2.9], "short"),
    ],
)
def test_swing_retracement_uses_confirmed_leg_and_050_to_0786_band(
    closes: list[float], side: str
) -> None:
    result = build_swing_retracement_features(_bars(closes), swing_period=1, atr_mult=0.0)

    assert result.iloc[-1][f"standard_deviation_entry_{side}"] == 1.0
    assert result.iloc[-1]["standard_deviation_leg_direction"] == (1.0 if side == "long" else -1.0)
    fraction = result.iloc[-1]["standard_deviation_retracement_fraction"]
    assert 0.5 <= fraction <= 0.786
    assert (
        result.iloc[-1]["standard_deviation_band_low"]
        < result.iloc[-1]["standard_deviation_band_high"]
    )
    for level in SWING_LEVELS:
        token = level_token(level)
        assert f"standard_deviation_level_{token}_price" in result
        assert f"standard_deviation_level_{token}_distance" in result
    assert result.iloc[-1]["standard_deviation_level_0_5_distance"] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize(
    ("closes", "one_anchor", "zero_anchor"),
    [
        ([1, 2, 3, 2, 1, 2, 3, 4, 2.2], "last_swing_low", "last_swing_high"),
        ([4, 3, 2, 3, 4, 3, 2, 1, 2.9], "last_swing_high", "last_swing_low"),
    ],
)
def test_swing_level_endpoints_follow_the_entry_idea_direction(
    closes: list[float], one_anchor: str, zero_anchor: str
) -> None:
    bars = _bars(closes)
    structure = structure_levels(bars, swing_period=1)
    result = build_swing_retracement_features(bars, swing_period=1, atr_mult=0.0)
    row = result.iloc[-1]
    pivots = structure.iloc[-1]

    assert row["standard_deviation_level_1_price"] == pytest.approx(pivots[one_anchor])
    assert row["standard_deviation_level_0_price"] == pytest.approx(pivots[zero_anchor])
    assert row["standard_deviation_leg_direction"] == (
        1.0 if one_anchor == "last_swing_low" else -1.0
    )


@pytest.mark.parametrize(
    ("closes", "direction"),
    [
        ([1, 2, 3, 2, 1, 2, 3, 4, 2.2], 1.0),
        ([4, 3, 2, 3, 4, 3, 2, 1, 2.9], -1.0),
    ],
)
def test_swing_extension_levels_project_beyond_confirmed_leg_end(
    closes: list[float], direction: float
) -> None:
    bars = _bars(closes)
    structure = structure_levels(bars, swing_period=1, atr_mult=0.0)
    result = build_swing_retracement_features(bars, swing_period=1, atr_mult=0.0)
    row = result.iloc[-1]
    swing_high = float(structure.iloc[-1]["last_swing_high"])
    swing_low = float(structure.iloc[-1]["last_swing_low"])
    span = swing_high - swing_low
    leg_end = swing_high if direction > 0 else swing_low

    assert row["standard_deviation_leg_direction"] == direction
    assert row["standard_deviation_level_0_price"] == pytest.approx(leg_end)
    assert row["standard_deviation_level_neg_0_5_price"] == pytest.approx(
        leg_end + direction * 0.5 * span
    )


def test_swing_retracement_does_not_use_unconfirmed_future_pivot() -> None:
    bars = _bars([1, 2, 3, 2, 1, 2, 3, 4, 2.2])
    prefix = build_swing_retracement_features(bars.iloc[:8], swing_period=1, atr_mult=0.0)
    complete = build_swing_retracement_features(bars, swing_period=1, atr_mult=0.0)

    assert_frame_equal(prefix, complete.iloc[:8])
    assert complete.iloc[7]["standard_deviation_entry_long"] == 0.0
    assert complete.iloc[8]["standard_deviation_entry_long"] == 1.0


def test_swing_extension_levels_expire_when_body_closes_beyond_level_zero() -> None:
    bars = _bars([1, 2, 3, 2, 1, 2, 3, 4, 2.2, 5.0])
    result = build_swing_retracement_features(bars, swing_period=1, atr_mult=0.0)

    assert result.iloc[8]["standard_deviation_leg_valid"] == 1.0
    assert result.iloc[8]["standard_deviation_leg_direction"] == 1.0
    assert np.isfinite(result.iloc[8]["standard_deviation_level_neg_4_price"])
    assert result.iloc[9]["standard_deviation_leg_valid"] == 0.0
    assert result.iloc[9]["standard_deviation_leg_direction"] == 0.0
    assert np.isnan(result.iloc[9]["standard_deviation_level_neg_4_price"])


def test_swing_retracement_leg_expires_only_after_close_exceeds_0786_envelope() -> None:
    initial_bars = _bars([1, 2, 3, 2, 1, 2, 3, 4, 2.2])
    pivots = structure_levels(initial_bars, swing_period=1, atr_mult=0.0)
    swing_high = float(pivots.iloc[-1]["last_swing_high"])
    swing_low = float(pivots.iloc[-1]["last_swing_low"])
    exact_boundary = swing_high - 0.786 * (swing_high - swing_low)
    bars = _bars([1, 2, 3, 2, 1, 2, 3, 4, 2.2, exact_boundary, exact_boundary - 0.001])
    result = build_swing_retracement_features(bars, swing_period=1, atr_mult=0.0)

    assert result.iloc[8]["standard_deviation_leg_valid"] == 1.0
    assert result.iloc[9]["standard_deviation_leg_valid"] == 1.0
    assert result.iloc[9]["standard_deviation_retracement_fraction"] == pytest.approx(0.786)
    assert result.iloc[10]["standard_deviation_leg_valid"] == 0.0


@pytest.mark.parametrize(
    ("low", "high"),
    [(0.5, 0.5), (-0.1, 0.5), (0.2, 1.1)],
)
def test_swing_retracement_rejects_invalid_band(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="retracement bounds"):
        build_swing_retracement_features(
            _bars([1, 2, 1]), retracement_low=low, retracement_high=high
        )


def test_swing_retracement_rejects_levels_with_colliding_column_tokens() -> None:
    with pytest.raises(ValueError, match="duplicate feature column tokens"):
        build_swing_retracement_features(
            _bars([1, 2, 1]),
            swing_period=1,
            level_values=(0.12345671, 0.12345672),
        )


def test_entry_ideas_emit_only_requested_timeframe_columns() -> None:
    higher = {"M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"}
    source = pd.DataFrame(
        {
            "fvg_retest_bull": [1.0],
            "M5_fvg_retest_bull": [1.0],
            "H1_fvg_retest_bull": [1.0],
        }
    )

    m1_only = build_entry_idea_features(source, timeframes=["M1"])
    full = build_entry_idea_features(source)

    assert not [column for column in m1_only.columns if set(column.split("_")) & higher]
    assert [column for column in full.columns if set(column.split("_")) & higher]
    assert m1_only.loc[0, "entry_idea_fvg_retest_M1_long"] == 1.0
    assert "entry_idea_fvg_retest_H1_long" not in m1_only.columns
    assert "entry_idea_fvg_retest_H1_long" in full.columns
    with pytest.raises(ValueError, match="unsupported entry-idea timeframes"):
        build_entry_idea_features(source, timeframes=["M2"])


def test_entry_idea_context_ifvg_unretested_confirmed_tf_codes() -> None:
    from types import SimpleNamespace

    base_row = {
        "entry_idea_ifvg_unretested_long": 1.0,
        "M1_ifvg_unretested_bull": 1.0,
        "ifvg_bull_confirmed": 1.0,
    }
    ctx_m5 = entry_idea_context({**base_row, "ifvg_bull_confirmation_tf_code": 5.0}, 1)
    assert ctx_m5["timeframes"]["ifvg_unretested"] == ["M5"]
    assert ctx_m5["gap_reactions"]["IFVG"] == ["M5"]

    ctx_zero = entry_idea_context({**base_row, "ifvg_bull_confirmation_tf_code": 0.0}, 1)
    assert ctx_zero["timeframes"]["ifvg_unretested"] == ["M1"]
    assert ctx_zero["gap_reactions"]["IFVG"] == ["M1"]

    # Also exercise the fast numpy-view path (_entry_idea_context_fast).
    cols = [
        "entry_idea_ifvg_unretested_long",
        "M1_ifvg_unretested_bull",
        "ifvg_bull_confirmed",
        "ifvg_bull_confirmation_tf_code",
    ]
    col_to_idx = {name: i for i, name in enumerate(cols)}
    fast_m5 = SimpleNamespace(_values=np.array([1.0, 1.0, 1.0, 5.0]), _col_to_idx=col_to_idx)
    assert entry_idea_context(fast_m5, 1)["timeframes"]["ifvg_unretested"] == ["M5"]

    fast_zero = SimpleNamespace(_values=np.array([1.0, 1.0, 1.0, 0.0]), _col_to_idx=col_to_idx)
    assert entry_idea_context(fast_zero, 1)["gap_reactions"]["IFVG"] == ["M1"]

    cols_no_code = cols[:3]
    fast_no_code = SimpleNamespace(
        _values=np.array([1.0, 1.0, 1.0]),
        _col_to_idx={name: i for i, name in enumerate(cols_no_code)},
    )
    assert entry_idea_context(fast_no_code, 1)["timeframes"]["ifvg_unretested"] == ["M1"]


def test_setup_zone_bounds_reads_only_the_decision_row() -> None:
    row = pd.Series(
        {
            "M5_fvg_bull_active": 1.0,
            "M5_fvg_bull_low": 19_990.0,
            "M5_fvg_bull_high": 20_005.0,
        }
    )

    assert setup_zone_bounds(row, "fvg_retest", "M5", 1) == (19_990.0, 20_005.0)
    assert setup_zone_bounds(row, "fvg_retest", "M5", -1) is None
    assert setup_zone_bounds(row, "not_an_idea", "M5", 1) is None
    inactive = row.copy()
    inactive["M5_fvg_bull_active"] = 0.0
    assert setup_zone_bounds(inactive, "fvg_retest", "M5", 1) is None


def test_zone_contexts_reads_only_the_decision_row() -> None:
    row = pd.Series(
        {
            "M5_fvg_bull_active": 1.0,
            "M5_fvg_bull_low": 19_990.0,
            "M5_fvg_bull_high": 20_005.0,
            "M5_fvg_bear_active": 1.0,
            "M5_fvg_bear_low": 20_010.0,
            "M5_fvg_bear_high": 20_000.0,
        }
    )

    long_zones = zone_contexts(row, ["fvg_retest"], {"fvg_retest": ["M5"]}, "long")
    assert long_zones == [
        {
            "idea": "fvg_retest",
            "family": "fvg",
            "timeframe": "M5",
            "side": "bull",
            "low": 19_990.0,
            "high": 20_005.0,
        }
    ]
    # An inverted zone is dropped, and a row holding only the other side yields nothing.
    assert zone_contexts(row, ["fvg_retest"], {"fvg_retest": ["M5"]}, "short") == []
    inactive = row.copy()
    inactive["M5_fvg_bull_active"] = 0.0
    assert zone_contexts(inactive, ["fvg_retest"], {"fvg_retest": ["M5"]}, "long") == []
    # The output is a function of the single row passed in: an equal row gives an equal result.
    assert zone_contexts(row.copy(), ["fvg_retest"], {"fvg_retest": ["M5"]}, "long") == long_zones
