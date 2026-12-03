"""Timezone-aware train-start boundaries in market_data.splits.definitions."""

from __future__ import annotations

import pandas as pd

from market_data.splits.definitions import make_train_mask, split_train_test

# Six consecutive UTC midnights spanning the 2025/2026 boundary.
INDEX = pd.date_range("2025-12-30", periods=6, freq="D", tz="UTC")
TRAIN_START_AWARE = "2025-12-31T00:00:00+00:00"


def test_split_with_aware_train_start_keeps_rows_from_that_instant_through_train_end() -> None:
    bars = pd.DataFrame({"close": range(6)}, index=INDEX)
    features = pd.DataFrame({"f": range(6)}, index=INDEX)

    train_bars, test_bars, train_features, test_features = split_train_test(
        bars,
        features,
        train_end="2025-12-31",
        test_start="2026-01-01",
        train_start=TRAIN_START_AWARE,
    )

    assert list(train_bars.index) == [INDEX[1]]
    assert list(train_features.index) == [INDEX[1]]
    assert list(test_bars.index) == list(INDEX[2:])
    assert list(test_features.index) == list(INDEX[2:])


def test_make_train_mask_with_aware_train_start_selects_only_the_configured_range() -> None:
    mask = make_train_mask(INDEX, train_end="2025-12-31", train_start=TRAIN_START_AWARE)

    assert mask.tolist() == [False, True, False, False, False, False]
