"""The native news mask is the reference per-bar query, one flag per bar."""

from __future__ import annotations

from simulation.environment.native_facade import news_mask_from_env


class _Guarded:
    """A stand-in environment: the guard blocks bars 2 and 3 through the reference query."""

    _n_bars = 5

    def _news_spike_blocked(self, step_idx: int) -> bool:
        return step_idx in (2, 3)


def test_mask_has_one_flag_per_bar_from_the_reference_query() -> None:
    assert news_mask_from_env(_Guarded()) == [False, False, True, True, False]


class _Unguarded:
    _n_bars = 3

    def _news_spike_blocked(self, step_idx: int) -> bool:
        return False


def test_without_a_guard_every_flag_is_false() -> None:
    assert news_mask_from_env(_Unguarded()) == [False, False, False]


def test_entry_not_before_index_blocks_warmup_bars_in_native_mask() -> None:
    class _WarmupEnv(_Guarded):
        entry_not_before_index = 2

    assert news_mask_from_env(_WarmupEnv()) == [True, True, True, True, False]


def test_refusals_reject_nonzero_equity_log_growth_shaping_weights() -> None:
    from types import SimpleNamespace

    from simulation.environment.native_facade import refusals

    base_fn = SimpleNamespace(
        daily_room_weight=0.0,
        max_loss_room_weight=0.0,
        entry_friction_weight=0.0,
        realized_r_weight=0.0,
    )
    assert refusals(SimpleNamespace(reward_mode="equity_log_growth", reward_fn=base_fn)) == []
    shaped_fn = SimpleNamespace(
        daily_room_weight=0.5,
        max_loss_room_weight=0.0,
        entry_friction_weight=0.0,
        realized_r_weight=0.0,
    )
    assert refusals(SimpleNamespace(reward_mode="equity_log_growth", reward_fn=shaped_fn)) == [
        "reward_equity_log_growth_shaping"
    ]
