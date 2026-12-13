"""Verify observation caching and pre-padded HTF templates have zero aliasing hazards."""

from __future__ import annotations

import numpy as np

from decisioning.observations import pad_observation_window
from simulation.environment.observations.schema import (
    _prepare_and_pad_closed_window,
    _prepare_closed_window_with_prefix_cache,
    _PreparedWindowPrefixCacheEntry,
)


def test_prepare_and_pad_closed_window_matches_reference_and_has_no_aliasing() -> None:
    rng = np.random.default_rng(7)
    block = rng.normal(size=(40, 5)).astype(np.float32)
    block[3, 1] = np.nan
    block[14, 2] = np.inf
    starts = np.array([0, 5, 10, 15, 20, 25, 30, 35], dtype=np.int64)
    columns = np.array([0, 2, 4], dtype=np.int64)

    fast_cache: dict[str, _PreparedWindowPrefixCacheEntry] = {}
    ref_cache: dict[str, _PreparedWindowPrefixCacheEntry] = {}

    prev_win: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    prev_mask: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    prev_win_snapshot: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    prev_mask_snapshot: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None

    for decision in (0, 1, 5, 6, 10, 14, 15, 16, 20, 25, 39, 5):
        win, mask = _prepare_and_pad_closed_window(
            block,
            starts,
            decision,
            6,
            columns=columns,
            include_validity=True,
            cache_key="m5",
            cache=fast_cache,
            zero_fill=False,
        )
        ref_vals, _ = _prepare_closed_window_with_prefix_cache(
            block,
            starts,
            decision,
            6,
            columns=columns,
            include_validity=True,
            cache_key="m5",
            cache=ref_cache,
            write_current_row_directly=True,
        )
        ref_win, ref_mask = pad_observation_window(ref_vals, 6)

        assert np.array_equal(win, ref_win)
        assert np.array_equal(mask, ref_mask)

        if prev_win is not None and prev_win_snapshot is not None:
            assert np.array_equal(prev_win, prev_win_snapshot)
            assert prev_mask is not None and prev_mask_snapshot is not None
            assert np.array_equal(prev_mask, prev_mask_snapshot)

        # Mutating caller-owned outputs must not corrupt subsequent cached steps.
        prev_win_snapshot = win.copy()
        prev_mask_snapshot = mask.copy()
        prev_win = win
        prev_mask = mask

        win_copy_for_mutation, mask_copy_for_mutation = _prepare_and_pad_closed_window(
            block,
            starts,
            decision,
            6,
            columns=columns,
            include_validity=True,
            cache_key="m5",
            cache=fast_cache,
            zero_fill=False,
        )
        win_copy_for_mutation.fill(999.0)
        mask_copy_for_mutation.fill(-1.0)
        assert np.array_equal(prev_win, prev_win_snapshot)
        assert np.array_equal(prev_mask, prev_mask_snapshot)
