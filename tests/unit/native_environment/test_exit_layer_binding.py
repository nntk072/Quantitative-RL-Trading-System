"""The exit layer through the Python binding: the max-age guard closes through the engine, and invalid
layers are refused. The guard's arithmetic is pinned by the Rust tests in ``native/environment/tests/exits.rs``.
"""

from __future__ import annotations

import math

import pytest

qrl_native = pytest.importorskip("qrl_native")

from tests.unit.native_environment.env_differential_cases import build_cases  # noqa: E402
from tests.unit.native_environment.test_native_binding_differential import _make  # noqa: E402

CASE = next(case for case in build_cases() if case["name"] == "eod_ratchet_floor")


def _long(stop: int = 1, target: int = 10_000_000) -> dict[str, object]:
    return {"kind": "enter", "side": "buy", "lots": 1, "stop_ticks": stop, "target_ticks": target}


def test_max_age_layer_books_the_close_on_the_first_bar_after_fill_at_the_next_open() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_exit_layer({"max_age_hours": 1e-9})
    env.step(_long())
    assert env.position_lots == 1
    # Production (TradingEnv) holds through the entry bar's own decision and closes on the next: the guard reads the
    # decision bar and books its close at the following bar's open (D-67, D-103).
    env.step({"kind": "hold"})
    assert env.position_lots == 1
    env.step({"kind": "hold"})
    assert env.position_lots == 0, (
        "the age guard books the close at the next bar's open, as production does"
    )
    manual = [row for row in env.ledger() if row["reason"] == "manual_close"]
    assert len(manual) == 1


def test_without_the_layer_the_position_stays_open() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.step(_long())
    env.step({"kind": "hold"})
    assert env.position_lots == 1


@pytest.mark.parametrize(
    "layer",
    [
        {"max_age_hours": 0.0},
        {"max_age_hours": float("nan")},
        {
            "adverse_cut": {
                "max_loss_usd": -1.0,
                "respect_planned_risk": False,
                "planned_risk_mult": 1.1,
            }
        },
    ],
)
def test_invalid_layers_are_refused(layer: dict[str, object]) -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.set_exit_layer(layer)


def test_batch_layer_closes_the_position_in_every_row() -> None:
    from tests.unit.native_environment.test_batch_environment_parity import _make_batch

    batch = _make_batch(CASE, 2, 1)
    batch.set_exit_layer({"max_age_hours": 1e-9})
    batch.reset([0, 1], [CASE["seed"], CASE["seed"]])
    buy = [1.0, 1.0, 1.0, 10_000_000.0]
    batch.step(buy + buy, [True, True])
    batch.step([0.0] * 8, [True, True])
    batch.step([0.0] * 8, [True, True])
    closed_rows = {
        event["env_index"] for event in batch.drain_events() if event["reason"] == "manual_close"
    }
    assert closed_rows == {0, 1}


def test_breakeven_keys_are_accepted_and_invalid_ones_refused() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_exit_layer(
        {
            "breakeven": {"trigger_r": 1.0, "buffer_ticks": 0},
            "swing_high_column": 0,
            "swing_low_column": 1,
        }
    )
    with pytest.raises((ValueError, RuntimeError)):
        env.set_exit_layer({"breakeven": {"trigger_r": 1.0, "buffer_ticks": -1}})
    with pytest.raises((ValueError, RuntimeError)):
        env.set_exit_layer({"swing_high_column": 0})


def test_trailing_keys_are_accepted_and_a_negative_buffer_refused() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_exit_layer(
        {
            "trailing_buffer_points": 0.5,
            "swing_high_column": 0,
            "swing_low_column": 1,
        }
    )
    with pytest.raises((ValueError, RuntimeError)):
        env.set_exit_layer({"trailing_buffer_points": -0.5})


def test_entry_reference_setter_is_accepted() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_entry_reference(79_950)
    env.set_entry_reference(None)


def test_tick_series_attaches_before_reset_and_enables_tick_exits() -> None:
    env = _make(CASE)
    with pytest.raises((ValueError, RuntimeError)):
        env.set_exit_layer({"tick_exits": True})
    env.attach_ticks([1, 2], [80_000.0, 79_990.0], [80_000.5, 79_990.5])
    env.set_exit_layer({"tick_exits": True})
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_ticks([1], [80_000.0], [80_000.5])


def test_batch_tick_series_attaches_before_reset_and_refuses_after() -> None:
    from tests.unit.native_environment.test_batch_environment_parity import _make_batch

    batch = _make_batch(CASE, 2, 1)
    batch.attach_ticks([1, 2], [80_000.0, 79_990.0], [80_000.5, 79_990.5])
    batch.set_exit_layer({"tick_exits": True})
    batch.reset([0, 1], [CASE["seed"], CASE["seed"]])
    with pytest.raises((ValueError, RuntimeError)):
        batch.attach_ticks([1], [80_000.0], [80_000.5])


def test_session_end_key_is_accepted() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_exit_layer({"session_end": True})


def test_decided_action_is_accepted_and_holds_at_index_zero() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    transition = env.step(
        {
            "kind": "decided",
            "index": 0,
            "stop_buffer_ticks": 0,
            "risk_frac_low": 0.01,
            "risk_frac_high": 0.02,
            "rr_low": 1.0,
            "rr_high": 2.0,
        }
    )
    assert transition is not None
    assert env.position_lots == 0


def test_baseline_inputs_attach_one_tuple_per_bar_before_reset() -> None:
    env = _make(CASE)
    count = len(CASE["bars"])
    row = (False, False, False, False, False, False, False, False, False, False)
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_baseline_inputs([row] * (count - 1))
    env.attach_baseline_inputs([row] * count)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_baseline_inputs([row] * count)


def test_feature_names_attach_before_reset_and_not_after() -> None:
    env = _make(CASE)
    width = int(CASE["spec"]["feature_width"])
    env.attach_feature_names([f"f{index}" for index in range(width)])
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_feature_names([f"f{index}" for index in range(width)])


def test_po3_strategy_attaches_one_row_per_bar_before_reset() -> None:
    env = _make(CASE)
    count = len(CASE["bars"])
    row = [False] * 15
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_po3_strategy([row] * (count - 1), False)
    env.attach_po3_strategy([row] * count, True)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_po3_strategy([row] * count, False)


def test_distribution_strategy_attaches_one_row_per_bar_before_reset() -> None:
    env = _make(CASE)
    count = len(CASE["bars"])
    row = [0.0] * 11
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_distribution_strategy([row] * (count - 1), "legacy", 5)
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_distribution_strategy([row] * count, "unknown", 5)
    env.attach_distribution_strategy([row] * count, "legacy", 5)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_distribution_strategy([row] * count, "legacy", 5)


def test_structure_levels_attach_one_row_per_bar_before_reset() -> None:
    env = _make(CASE)
    count = len(CASE["bars"])
    row = [math.nan] * 6
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_structure_levels([row] * (count - 1))
    env.attach_structure_levels([row] * count)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_structure_levels([row] * count)
