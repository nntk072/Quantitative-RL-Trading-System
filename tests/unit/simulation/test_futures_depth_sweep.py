"""Finite depth contracts for futures market-order matching."""

from __future__ import annotations

from typing import Literal

import pytest

from simulation.environment.futures_execution import FuturesDepthBook, FuturesDepthLevel


def _book(
    levels: tuple[FuturesDepthLevel, ...], *, sequence_contiguous: bool = True
) -> FuturesDepthBook:
    return FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-feed",
        channel_id="depth-channel",
        reset_epoch="epoch-1",
        snapshot_sequence=10,
        source_sequence=12,
        event_index=1,
        source_time_ns=100,
        received_at_ns=110,
        available_at_ns=110,
        sequence_contiguous=sequence_contiguous,
        levels=levels,
    )


@pytest.mark.parametrize(
    ("side", "levels", "expected"),
    [
        (
            "buy",
            (
                FuturesDepthLevel("bid", 400, 4),
                FuturesDepthLevel("ask", 403, 2),
                FuturesDepthLevel("ask", 401, 1),
                FuturesDepthLevel("ask", 402, 3),
            ),
            ((401, 1), (402, 2)),
        ),
        (
            "sell",
            (
                FuturesDepthLevel("bid", 400, 1),
                FuturesDepthLevel("bid", 402, 2),
                FuturesDepthLevel("bid", 401, 3),
                FuturesDepthLevel("ask", 403, 4),
            ),
            ((402, 2), (401, 1)),
        ),
    ],
)
def test_market_order_sweeps_finite_depth_in_price_priority(
    side: Literal["buy", "sell"],
    levels: tuple[FuturesDepthLevel, ...],
    expected: tuple[tuple[int, int], ...],
) -> None:
    sweep = _book(levels).sweep_market_order(side, 3, order_arrival_time_ns=120, max_book_age_ns=30)

    assert tuple((fill.price_ticks, fill.contracts) for fill in sweep.fills) == expected
    assert sweep.filled_contracts == 3
    assert sweep.cancelled_contracts == 0


def test_partial_ioc_sweep_reports_only_depth_filled_and_cancelled_quantity() -> None:
    book = _book(
        (
            FuturesDepthLevel("bid", 400, 4),
            FuturesDepthLevel("ask", 401, 1),
            FuturesDepthLevel("ask", 402, 1),
        )
    )

    sweep = book.sweep_market_order("buy", 3, order_arrival_time_ns=120, max_book_age_ns=30)

    assert tuple((fill.price_ticks, fill.contracts) for fill in sweep.fills) == ((401, 1), (402, 1))
    assert sweep.filled_contracts == 2
    assert sweep.cancelled_contracts == 1


@pytest.mark.parametrize(
    ("levels", "sequence_contiguous"),
    [
        (
            (FuturesDepthLevel("bid", 400, 1), FuturesDepthLevel("ask", 401, 1)),
            False,
        ),
        (
            (FuturesDepthLevel("bid", 402, 1), FuturesDepthLevel("ask", 401, 1)),
            True,
        ),
    ],
)
def test_matching_book_refuses_gap_or_crossed_market(
    levels: tuple[FuturesDepthLevel, ...], sequence_contiguous: bool
) -> None:
    with pytest.raises(ValueError):
        _book(levels, sequence_contiguous=sequence_contiguous)


def test_matching_book_refuses_fill_before_availability_or_after_stale_bound() -> None:
    book = _book((FuturesDepthLevel("bid", 400, 1), FuturesDepthLevel("ask", 401, 1)))

    with pytest.raises(ValueError, match="available"):
        book.sweep_market_order("buy", 1, order_arrival_time_ns=109, max_book_age_ns=30)
    with pytest.raises(ValueError, match="stale"):
        book.sweep_market_order("buy", 1, order_arrival_time_ns=131, max_book_age_ns=30)


def test_matching_book_refuses_ambiguous_same_time_order_arrival() -> None:
    book = _book((FuturesDepthLevel("bid", 400, 1), FuturesDepthLevel("ask", 401, 1)))

    with pytest.raises(ValueError, match="same-time source ordering"):
        book.sweep_market_order("buy", 1, order_arrival_time_ns=110, max_book_age_ns=30)
