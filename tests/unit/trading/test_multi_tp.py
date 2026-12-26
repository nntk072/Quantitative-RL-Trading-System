from __future__ import annotations

import pytest

from trading.execution import Position
from trading.positions import reorder_remaining_targets, target_close_contracts, target_close_size


def test_final_target_closes_remainder_without_runner() -> None:
    pos = Position(
        direction=1,
        size=0.4,
        entry_price=100.0,
        margin_used=0.0,
        initial_size=1.0,
        tp_initial_size=1.0,
        tp3_price=103.0,
        tp_lot_fractions=(0.4,),
    )

    assert target_close_size(pos, 3, is_final=True) == pytest.approx(0.4)


def test_final_target_reserves_ema_runner_from_initial_size() -> None:
    pos = Position(
        direction=1,
        size=1.0,
        entry_price=100.0,
        margin_used=0.0,
        initial_size=1.0,
        tp_initial_size=1.0,
        tp3_price=103.0,
        tp_lot_fractions=(0.75,),
        ema_runner_fraction=0.25,
    )

    assert target_close_size(pos, 3, is_final=True) == pytest.approx(0.75)


def test_missing_slot_fraction_falls_back_to_equal_active_allocation() -> None:
    pos = Position(
        direction=1,
        size=0.8,
        entry_price=100.0,
        margin_used=0.0,
        initial_size=1.0,
        tp_initial_size=1.0,
        tp1_price=101.0,
        tp2_price=102.0,
        tp_lot_fractions=(0.2,),
    )

    assert target_close_size(pos, 2, is_final=False) == pytest.approx(0.5)


def test_futures_target_fractions_allocate_integer_contracts_and_preserve_remainder() -> None:
    pos = Position(
        direction=1,
        size=0.75,
        entry_price=100.0,
        margin_used=0.0,
        initial_size=0.75,
        tp_initial_size=0.75,
        futures_contracts=3,
        futures_initial_contracts=3,
        tp1_price=101.0,
        tp2_price=102.0,
        tp_lot_fractions=(0.34, 0.66),
    )

    assert target_close_contracts(pos, 1, is_final=False) == 1
    pos.futures_contracts = 2
    pos.size = 0.5
    pos.tp_hit_mask = 1
    pos.tp1_price = None
    assert target_close_contracts(pos, 2, is_final=True) == 2


def test_futures_final_target_keeps_runner_in_whole_contracts() -> None:
    pos = Position(
        direction=1,
        size=1.0,
        entry_price=100.0,
        margin_used=0.0,
        initial_size=1.0,
        tp_initial_size=1.0,
        futures_contracts=4,
        futures_initial_contracts=4,
        tp3_price=103.0,
        tp_lot_fractions=(0.75,),
        ema_runner_fraction=0.25,
    )

    assert target_close_contracts(pos, 3, is_final=True) == 3


def test_reorder_remaining_targets_removes_nonmonotonic_levels_and_updates_active_target() -> None:
    pos = Position(
        direction=1,
        size=0.6,
        entry_price=100.0,
        margin_used=0.0,
        tp1_price=102.0,
        tp2_price=101.0,
        tp3_price=103.0,
        tp_price=102.0,
    )

    reorder_remaining_targets(pos, point_size=0.01)

    assert pos.tp1_price == 102.0
    assert pos.tp2_price is None
    assert pos.tp3_price == 103.0
    assert pos.tp_price == 102.0
