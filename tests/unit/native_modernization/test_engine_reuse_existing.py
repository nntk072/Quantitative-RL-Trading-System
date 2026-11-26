"""Existing backend (contender 1): oracle replay, serialisation and in-process batching."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
from planning.native_modernization.engine_reuse import existing_backend as eb
from tests.unit.simulation.test_environment import test_trading_env_golden_traces as golden

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "planning/native_modernization/semantic_oracle/fixtures/env_trace.v1.json"


def test_copied_helpers_are_identical_to_the_golden_trace_helpers() -> None:
    bars_copy = eb.make_deterministic_bars(120)
    bars_ref = golden._make_deterministic_bars(120)
    pd.testing.assert_frame_equal(bars_copy, bars_ref)
    pd.testing.assert_frame_equal(eb.make_features(bars_copy), golden._make_features(bars_ref))


def test_oracle_replay_matches_the_frozen_trace_exactly_in_keys() -> None:
    frozen = json.loads(TRACE.read_text(encoding="utf-8"))["trace"]
    live = eb.run_oracle_episode()
    assert len(live["steps"]) == len(frozen["steps"])
    for got, want in zip(live["steps"], frozen["steps"], strict=True):
        assert got["key"] == want["key"]
        assert got["action"] == want["action"]
        assert got["terminated"] is want["terminated"]
        assert got["truncated"] is want["truncated"]
        assert got["position_open"] is want["position_open"]
        assert abs(got["reward"] - want["reward"]) <= 1e-12
        assert abs(got["equity"] - want["equity"]) <= 1e-6


def test_existing_env_pickle_resume_is_identical() -> None:
    env = eb.make_env()
    actions = eb.ORACLE_ACTIONS
    for a in actions[:20]:
        env.step(int(a))
    blob = pickle.dumps(env)
    tail_ref = [float(env.step(int(a))[1]) for a in actions[20:40]]
    resumed = pickle.loads(blob)
    tail_resumed = [float(resumed.step(int(a))[1]) for a in actions[20:40]]
    assert tail_resumed == tail_ref


def test_existing_envs_interleave_in_one_process_without_cross_talk() -> None:
    reference = eb.run_oracle_episode()["steps"]
    envs = [eb.make_env() for _ in range(3)]
    outs: list[list[float]] = [[] for _ in envs]
    for action in eb.ORACLE_ACTIONS[: len(reference)]:
        for env, out in zip(envs, outs, strict=True):
            out.append(float(env.step(int(action))[1]))
    rewards = [s["reward"] for s in reference]
    assert all(out == rewards for out in outs)
