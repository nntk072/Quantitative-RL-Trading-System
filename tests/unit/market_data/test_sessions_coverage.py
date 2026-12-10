"""Source-clock guards in market_data.transforms.sessions.ny_session_mask."""

from __future__ import annotations

import pandas as pd
import pytest

from market_data.transforms import sessions

NAIVE_INDEX = pd.DatetimeIndex(["2026-01-05 10:00", "2026-01-05 18:00"])


def test_unsupported_source_clock_model_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported source clock model"):
        sessions.ny_session_mask(
            NAIVE_INDEX, session_tz="Europe/Helsinki", source_clock_model="made_up_clock"
        )


def test_non_native_clock_with_a_naive_reference_index_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No registered non-native model returns a naive index, so the reference step is stubbed to
    # produce one; this exercises the guard that stops such a clock from being treated as native.
    monkeypatch.setattr(sessions, "session_reference_index", lambda index, model: index)

    with pytest.raises(ValueError, match="requires a timezone-aware index"):
        sessions.ny_session_mask(
            NAIVE_INDEX, session_tz="Europe/Helsinki", source_clock_model="europe_helsinki"
        )


def test_helsinki_clock_interprets_naive_labels_and_returns_a_mask() -> None:
    mask = sessions.ny_session_mask(
        NAIVE_INDEX, session_tz="Europe/Helsinki", source_clock_model="europe_helsinki"
    )

    assert len(mask) == len(NAIVE_INDEX)
    assert mask.dtype == bool
