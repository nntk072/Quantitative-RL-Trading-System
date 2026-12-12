"""Readable figure labels: the run catalogue, the feature-name grammar, and seeded identifiers."""

from __future__ import annotations

import pytest

from evaluation.plotting.shared.labels import RUN_LABELS, display_label, feature_label

FEATURE_READINGS = [
    ("M5_ifvg_bull_low", "M5 bullish IFVG low"),
    ("M15_fvg_bear_retest_confirmed_at_t", "M15 bearish FVG retest confirmed at bar t"),
    ("H1_ema_200_dist", "H1 EMA-200 distance"),
    ("M5_ret_15", "M5 return over 15 bars"),
    ("asian_ct_close", "Asia session close (Chicago time)"),
    ("price_to_london_high_atr", "Price to London high distance (ATR)"),
    ("price_in_ifvg_bear", "Price inside bearish IFVG"),
    ("fvg_in_bear", "Inside bearish FVG"),
    ("M3_ifvg_bull_distance_atr", "M3 bullish IFVG distance (ATR)"),
    ("D1_po3_manipulation_active", "D1 PO3 manipulation active"),
    ("stoch_d", "Stochastic %D"),
    ("M3_minus_di", "M3 minus DI"),
    ("prev_ny_high", "Previous New York session high"),
    ("lastweek_high", "Last week's high"),
    ("M5_sweep_low", "M5 swept low level"),
    ("sweep_velocity_bullish", "Bullish sweep velocity"),
    ("reachable_r", "Reachable reward (take-profit ÷ stop)"),
    ("vwap_dist", "Distance to VWAP"),
]

# Legacy v102 price-level columns: slot 1 is the newest swing.
LEGACY_SWING_READINGS = [
    ("swing_high_1", "Newest swing high (price)"),
    ("swing_high_2", "Second newest swing high (price)"),
    ("swing_low_3", "Third newest swing low (price)"),
]

SEEDED = [
    ("ladder_a4a_entry_fsm_hidden__seed42", "Entry state machine, hidden state, seed 42"),
    ("price_only_m1 42", "Price-only, M1 bars (control), seed 42"),
    ("control seed42", "Control campaign, seed 42"),
]


@pytest.mark.parametrize("identifier", sorted(RUN_LABELS))
def test_catalogue_label_is_readable_and_stable(identifier: str) -> None:
    label = display_label(identifier)
    assert label == RUN_LABELS[identifier]
    assert "_" not in label
    assert display_label(label) == label


@pytest.mark.parametrize(("name", "expected"), FEATURE_READINGS + LEGACY_SWING_READINGS)
def test_feature_name_reads_in_plain_language(name: str, expected: str) -> None:
    assert feature_label(name) == expected
    assert display_label(name) == expected


@pytest.mark.parametrize(("identifier", "expected"), SEEDED)
def test_seeded_identifier_keeps_its_seed(identifier: str, expected: str) -> None:
    assert display_label(identifier) == expected


@pytest.mark.parametrize("readable", ["Price-only, M1 bars (control)", "returns", "Long entry"])
def test_readable_text_passes_through_unchanged(readable: str) -> None:
    assert display_label(readable) == readable


def test_unknown_identifier_is_read_word_by_word() -> None:
    assert display_label("new_thing_here") == "New thing here"


def test_every_reading_is_idempotent() -> None:
    for name, expected in FEATURE_READINGS + LEGACY_SWING_READINGS + SEEDED:
        assert display_label(expected) == expected, name
