"""Phase scheduler (ENGINE-REUSE-TRIAL item 4): global time order, no cross-talk between lanes."""

from __future__ import annotations

from pathlib import Path

import pytest
from planning.native_modernization.engine_reuse.fixture import load_bar_tape
from planning.native_modernization.engine_reuse.minimal_engine import MinimalEventEngine
from planning.native_modernization.engine_reuse.phase_scheduler import run_lanes, schedule
from planning.native_modernization.engine_reuse.spike import scenarios
from planning.native_modernization.engine_reuse.tape import load_tape

ROOT = Path(__file__).resolve().parents[3]
SCEN = scenarios(ROOT)


def test_schedule_is_globally_ordered_with_lane_index_as_the_tie_break() -> None:
    events = schedule([[10, 30, 50], [10, 20], [5, 25, 45, 60]])
    keys = [(event.ts_ns, event.lane) for event in events]
    assert keys == sorted(keys)
    ties = [event for event in events if event.ts_ns == 10]
    assert [event.lane for event in ties] == [0, 1]


def test_non_increasing_lane_timestamps_are_refused() -> None:
    with pytest.raises(ValueError, match="lane 1"):
        schedule([[1, 2], [5, 5]])


def test_mismatched_action_counts_are_refused() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    engines = [MinimalEventEngine(tape, sc.config)]
    with pytest.raises(ValueError, match="one action per bar"):
        run_lanes(engines, [tape.ts_ns.tolist()], [[0, 1]])


def test_lanes_driven_in_global_order_match_each_lane_run_alone() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))[:40]
    stamps = tape.ts_ns.tolist()
    lanes = 4
    engines = [MinimalEventEngine(tape, sc.config) for _ in range(lanes)]
    lane_ts = [stamps[: len(actions) + 1] for _ in range(lanes)]
    scheduled = run_lanes(engines, lane_ts, [actions] * lanes)

    alone = MinimalEventEngine(tape, sc.config)
    expected = [alone.reset()] + [alone.step(a) for a in actions]
    for records in scheduled:
        assert [r.equity for r in records] == [r.equity for r in expected]


def test_scheduled_lanes_on_shifted_clocks_keep_their_own_results() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))[:30]
    stamps = tape.ts_ns.tolist()[: len(actions) + 1]
    # Lane k sees the same bars shifted by k nanoseconds: the global order interleaves the lanes.
    lane_ts = [[t + k for t in stamps] for k in range(3)]
    engines = [MinimalEventEngine(tape, sc.config) for _ in range(3)]
    scheduled = run_lanes(engines, lane_ts, [actions] * 3)

    alone = MinimalEventEngine(tape, sc.config)
    expected = [alone.reset().equity] + [alone.step(a).equity for a in actions]
    for records in scheduled:
        assert [r.equity for r in records] == expected
    order = schedule(lane_ts)
    assert [event.lane for event in order[:3]] == [0, 1, 2]
