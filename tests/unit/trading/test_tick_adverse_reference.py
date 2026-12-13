"""Behavior contract for tick-based adverse slippage measured against a reference price."""

from __future__ import annotations

import pytest

from trading.execution import adverse_points_vs_reference


@pytest.mark.parametrize(
    ("direction", "opening", "quote", "reference", "expected"),
    [
        # Opening long buys the ask: the bid rising above the open is adverse.
        (1, True, (100.4, 101.0), 100.0, 0.4),
        # Opening short sells the bid: the bid falling below the open is adverse.
        (-1, True, (99.6, 100.2), 100.0, 0.4),
        # A favourable move is never negative slippage.
        (1, True, (99.5, 100.1), 100.0, 0.0),
        # Closing long sells the bid: the bid below the stop level is adverse.
        (1, False, (97.0, 97.6), 98.0, 1.0),
        # Closing short buys the ask: the ask above the stop level is adverse.
        (-1, False, (102.0, 102.8), 102.0, 0.8),
        # A stop filled better than its level costs nothing.
        (1, False, (99.0, 99.6), 98.0, 0.0),
    ],
)
def test_adverse_distance_is_measured_from_the_reference(
    direction: int,
    opening: bool,
    quote: tuple[float, float],
    reference: float,
    expected: float,
) -> None:
    assert adverse_points_vs_reference(quote, direction, reference, opening=opening) == (
        pytest.approx(expected)
    )


def test_adverse_distance_rejects_bad_direction_and_reference() -> None:
    with pytest.raises(ValueError, match="direction"):
        adverse_points_vs_reference((100.0, 100.5), 0, 100.0, opening=True)
    with pytest.raises(ValueError, match="finite"):
        adverse_points_vs_reference((100.0, 100.5), 1, float("nan"), opening=True)
