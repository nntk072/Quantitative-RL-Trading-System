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
