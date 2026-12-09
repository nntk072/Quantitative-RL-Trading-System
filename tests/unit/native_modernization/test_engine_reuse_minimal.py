"""Minimal event engine (contender 2): hand expectations, invariants and resume."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from planning.native_modernization.engine_reuse.contract import SpikeConfig
from planning.native_modernization.engine_reuse.fixture import load_bar_tape
from planning.native_modernization.engine_reuse.minimal_engine import MinimalEventEngine
from planning.native_modernization.engine_reuse.spike import MAIN_CSV_SHA256, scenarios
from planning.native_modernization.engine_reuse.tape import load_tape

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "planning/native_modernization/engine_reuse/fixtures"
EXPECTATIONS = json.loads((FIXTURES / "micro_expectations.json").read_text(encoding="utf-8"))
SCEN = scenarios(ROOT)
MICRO = sorted(EXPECTATIONS["scenarios"])
MAIN = ["main_structured_119", "main_random_119", "main_structured_floor18"]


def _run(name: str) -> list[Any]:
    sc = SCEN[name]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))
    engine = MinimalEventEngine(tape, sc.config)
    records = [engine.reset()]
    for action in actions:
        rec = engine.step(action)
        records.append(rec)
        if rec.truncated:
            break
    return records


@pytest.mark.parametrize("name", MICRO)
def test_micro_fixture_matches_hand_calculation(name: str) -> None:
    expect = EXPECTATIONS["scenarios"][name]
    records = _run(name)
    fills = [
        (r.valuation_bar, f.reason, f.direction, round(f.price, 9))
        for r in records
        for f in r.fills
    ]
    want = [(e["bar"], e["reason"], e["direction"], round(e["price"], 9)) for e in expect["fills"]]
    assert fills == want
    equity: dict[int, float] = {}
    for r in records:
        equity.setdefault(r.valuation_bar, r.equity)
    for bar, value in expect["equity_after_bar"].items():
        assert math.isclose(equity[int(bar)], value, abs_tol=1e-6), (name, bar)
    hits = [r for r in records if r.breach is not None]
    if expect["breach"] is None:
        assert not hits
    else:
        assert [(r.valuation_bar, r.breach) for r in hits] == [
            (expect["breach"]["bar"], expect["breach"]["reason"])
        ]
        assert hits[0].reward == pytest.approx(expect["breach"]["reward"], abs=1e-12)
    for want_risk in expect["risk_outcomes"]:
        found = [
            x
            for r in records
            for x in r.risk
            if x.key.bar == want_risk["bar"]
            and x.outcome == want_risk["outcome"]
            and ("action" not in want_risk or x.action == want_risk["action"])
        ]
        assert found, (name, want_risk)
    assert records[-1].truncated is expect["truncated_last_step"]


@pytest.mark.parametrize("name", MICRO + MAIN)
def test_event_keys_are_strictly_increasing_and_unique(name: str) -> None:
    keys = [tuple(k.as_list()) for r in _run(name) for k in r.keys]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("name", MAIN)
def test_account_identity_and_entries_follow_the_previous_mask(name: str) -> None:
    records = _run(name)
    for r in records:
        assert r.equity == pytest.approx(r.balance + r.open_pnl, abs=1e-6)
    for prev, cur in zip(records, records[1:], strict=False):
        if cur.truncated or cur.action not in (1, 2):
            continue
        decided = [x for x in cur.risk if x.key.bar == cur.valuation_bar and x.action == cur.action]
        if decided and decided[0].outcome == "accepted":
            assert prev.mask[cur.action], (name, cur.valuation_bar)


def test_invalid_actions_and_call_order_fail_closed() -> None:
    sc = SCEN["micro_ambiguous_v1"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    engine = MinimalEventEngine(tape, sc.config)
    with pytest.raises(RuntimeError, match="reset"):
        engine.step(0)
    engine.reset()
    for bad in (4, -1, 1.5, True):
        with pytest.raises(ValueError):
            engine.step(bad)  # type: ignore[arg-type]


def test_snapshot_restore_resumes_identically() -> None:
    sc = SCEN["main_random_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))
    engine = MinimalEventEngine(tape, sc.config)
    engine.reset()
    for a in actions[:40]:
        engine.step(a)
    blob = engine.snapshot()
    tail_a = [engine.step(a).equity for a in actions[40:]]
    resumed = MinimalEventEngine(tape, sc.config)
    resumed.restore(blob)
    tail_b = [resumed.step(a).equity for a in actions[40:]]
    assert tail_a == tail_b


def test_reset_clears_an_open_position_from_the_previous_episode() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))
    fresh = MinimalEventEngine(tape, sc.config)
    fresh_eq = [fresh.reset().equity] + [fresh.step(a).equity for a in actions[:30]]
    reused = MinimalEventEngine(tape, sc.config)
    reused.reset()
    for a in actions[:3]:
        reused.step(a)
    reused_eq = [reused.reset().equity] + [reused.step(a).equity for a in actions[:30]]
    assert fresh_eq == reused_eq


def test_main_tape_covers_protective_exits_without_breach() -> None:
    records = _run("main_structured_119")
    reasons = {f.reason for r in records for f in r.fills}
    assert {"entry", "stop", "target", "flatten"} <= reasons
    assert all(r.breach is None for r in records)


def test_reward_is_log_growth_on_non_breach_steps() -> None:
    records = _run("main_random_119")
    for prev, cur in zip(records, records[1:], strict=False):
        if cur.truncated or cur.breach is not None:
            continue
        assert cur.reward == pytest.approx(math.log(cur.equity / prev.equity), abs=1e-12)


def test_independent_engines_interleave_without_cross_talk() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))[:60]
    reference = MinimalEventEngine(tape, sc.config)
    ref = [reference.reset().equity] + [reference.step(a).equity for a in actions]
    lanes = [MinimalEventEngine(tape, sc.config) for _ in range(4)]
    outs = [[lane.reset().equity] for lane in lanes]
    for a in actions:
        for lane, out in zip(lanes, outs, strict=True):
            out.append(lane.step(a).equity)
    assert all(out == ref for out in outs)


def test_config_defaults_and_main_digest_are_the_documented_values() -> None:
    cfg = SpikeConfig()
    assert (cfg.stop_distance, cfg.target_distance, cfg.lots) == (15.0, 10.0, 1.0)
    assert cfg.account_floor == 90_000.0
    assert load_bar_tape(FIXTURES / "tape_m1_120.csv", MAIN_CSV_SHA256).sha256 == MAIN_CSV_SHA256
