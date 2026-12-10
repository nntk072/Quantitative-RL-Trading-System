"""Anchors the environment window semantics to the real ``TradingEnv`` (NATIVE-ENVIRONMENT).

The reference oracle's sequence window is checked against the observations that the real
``TradingEnv`` emits on a hold-only tape. The real environment's ``seq`` is the raw feature rows
strictly before the current step index, left-padded with a mask. Trade parity against
``TradingEnv`` is not checked here: decoding, sizing and structural levels are not ported.
"""

from __future__ import annotations

import numpy as np

from simulation.environment.env import TradingEnv
from tests.unit.native_environment.reference_env_oracle import reference_sequence_window
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_env,
    _make_features,
)


def test_sequence_window_matches_real_trading_env_on_hold_tape() -> None:
    env = _make_env(seed=42)
    obs, _ = env.reset(seed=42)
    features = env._obs_features_arr.astype(np.float64).tolist()
    sessions = None if env._session_ids_arr is None else [int(v) for v in env._session_ids_arr]
    width = int(env._obs_features_arr.shape[1])
    checked = 0
    for _ in range(8):
        step_index = int(env.step_idx)
        window = int(env.obs_window)
        expected_seq, expected_mask = reference_sequence_window(
            features, sessions, step_index, window, width
        )
        np.testing.assert_allclose(obs["seq"], expected_seq, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(obs["seq_mask"], expected_mask)
        checked += 1
        obs, _, _, _, _ = env.step(19)
    assert checked == 8


def test_sequence_window_clipped_by_session_matches_real_trading_env() -> None:
    """Session clipping of the real TradingEnv (session_id column) matches the reference window.

    With seed 42 the episode starts at bar 60. The session of bars 62 onward differs from bars 0 to
    61, so the decision at bar 62 is the first of its session: its window must hold no rows.
    """
    bars = _make_deterministic_bars()
    bars["session_id"] = (np.arange(len(bars)) >= 62).astype(np.int64)
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
    )
    obs, _ = env.reset(seed=42)
    assert int(env.step_idx) == 60
    features = env._obs_features_arr.astype(np.float64).tolist()
    assert env._session_ids_arr is not None
    sessions = [int(v) for v in env._session_ids_arr]
    width = int(env._obs_features_arr.shape[1])
    checked_boundary = False
    for _ in range(8):
        step_index = int(env.step_idx)
        expected_seq, expected_mask = reference_sequence_window(
            features, sessions, step_index, int(env.obs_window), width
        )
        np.testing.assert_allclose(obs["seq"], expected_seq, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(obs["seq_mask"], expected_mask)
        if step_index == 62:
            checked_boundary = True
            assert not np.any(obs["seq_mask"]), "the first bar of a session sees no earlier row"
        obs, _, _, _, _ = env.step(19)
    assert checked_boundary
