"""Batched native environment parity (BATCHED-ENVIRONMENT, offline core).

Every row of ``qrl_native.BatchTradingEnvironment`` must equal a single ``qrl_native.TradingEnvironment``
run in lockstep on the same inputs. Statuses, rewards, flags, equity, ledgers and observations are
compared exactly against the single native environment, because both run the same kernel. The
Python reference of NATIVE-ENVIRONMENT is compared at the same tolerances as the single binding.
Batch-level refusals must raise before any row changes. The tests are skipped unless the extension
module with the batch class is importable, for example after ``cargo build -p qrl-native`` with the
library copied to a directory on ``PYTHONPATH``.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from tests.unit.native_environment.env_differential_cases import build_cases
from tests.unit.native_environment.reference_env_oracle import run_reference

qrl_native = pytest.importorskip("qrl_native")
if not hasattr(qrl_native, "BatchTradingEnvironment"):
    pytest.skip("qrl_native lacks BatchTradingEnvironment", allow_module_level=True)

OBSERVATION_TOLERANCE = 1e-6
REWARD_TOLERANCE = 1e-12

STATUS_IDLE = 0
STATUS_STEPPED = 1
STATUS_REFUSED = 2
STATUS_FAILED = 3

REASON_NONE = 0
REASON_NOT_READY = 1
REASON_TRUNCATED = 2
REASON_INVALID_ACTION = 3
REASON_BREACH = 4
REASON_EXECUTION = 5
REASON_OTHER = 6
REASON_TERMINATED = 7


def _close(got: float, want: float, tolerance: float) -> bool:
    return abs(got - want) <= tolerance * abs(want) + 1e-15


def _row(action: dict[str, Any]) -> list[float]:
    if action["kind"] == "hold":
        return [0.0, 0.0, 0.0, 0.0]
    intent = 1.0 if action["side"] == "buy" else 2.0
    return [
        intent,
        float(action["lots"]),
        float(action["stop_ticks"]),
        float(action["target_ticks"]),
    ]


def _flat(actions: list[dict[str, Any]]) -> list[float]:
    return [value for action in actions for value in _row(action)]


def _expected_reason(message: str) -> int:
    if "terminated by a breach" in message:
        return REASON_TERMINATED
    if "invalid action" in message:
        return REASON_INVALID_ACTION
    if "not ready" in message:
        return REASON_NOT_READY
    if "truncated" in message:
        return REASON_TRUNCATED
    if "breach" in message:
        return REASON_BREACH
    if "execution error" in message:
        return REASON_EXECUTION
    return REASON_OTHER


def _single_step(env: Any, action: dict[str, Any]) -> tuple[bool, Any]:
    """Returns ``(True, transition)`` when the step applied, else ``(False, message)``."""
    try:
        return True, env.step(action)
    except (RuntimeError, ValueError) as error:
        return False, str(error)


def _make_batch(case: dict[str, Any], count: int, threads: int) -> Any:
    return qrl_native.BatchTradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        count,
        threads,
        case["session_ids"],
        "full",
        case.get("day_ids"),
    )


def _row_observation(columns: dict[str, Any], row: int) -> dict[str, Any]:
    return {
        "decision_index": columns["decision_index"][row],
        "seq": columns["seq"][row],
        "seq_mask": columns["seq_mask"][row],
        "account": columns["account"][row],
    }


def _equal(a: Any, b: Any) -> bool:
    """Exact equality that compares numpy arrays element-wise (the binding returns arrays, not lists)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _assert_observation_exact(got: dict[str, Any], want: dict[str, Any]) -> None:
    assert got["decision_index"] == want["decision_index"]
    assert _equal(got["seq"], want["seq"])
    assert _equal(got["seq_mask"], want["seq_mask"])
    assert _equal(got["account"], want["account"])


def _assert_observation_reference(got: dict[str, Any], want: dict[str, Any]) -> None:
    assert got["decision_index"] == want["decision_index"]
    assert len(got["seq"]) == len(want["seq"])
    for a, b in zip(got["seq"], want["seq"], strict=True):
        assert _close(a, b, OBSERVATION_TOLERANCE)
    assert _equal(got["seq_mask"], want["seq_mask"])
    for a, b in zip(got["account"], want["account"], strict=True):
        assert _close(a, b, OBSERVATION_TOLERANCE)


def _assert_row_matches_single(
    columns: dict[str, Any], row: int, single: Any, action: dict[str, Any]
) -> None:
    applied, outcome = _single_step(single, action)
    if applied:
        assert columns["status"][row] == STATUS_STEPPED, f"row {row} status"
        assert columns["reason"][row] == REASON_NONE
        assert columns["reward"][row] == outcome["reward"]
        assert columns["terminated"][row] is outcome["terminated"]
        assert columns["truncated"][row] is outcome["truncated"]
        assert columns["equity_cents"][row] == outcome["equity_cents"]
        _assert_observation_exact(_row_observation(columns, row), outcome["observation"])
    else:
        assert columns["status"][row] in (STATUS_REFUSED, STATUS_FAILED), f"row {row} status"
        assert columns["reason"][row] == _expected_reason(outcome), f"row {row} reason"
        assert columns["reward"][row] == 0.0
        assert columns["equity_cents"][row] == 0


def _drained_ledgers(batch: Any, count: int) -> list[list[dict[str, Any]]]:
    ledgers: list[list[dict[str, Any]]] = [[] for _ in range(count)]
    for event in batch.drain_events():
        entry = dict(event)
        index = entry.pop("env_index")
        ledgers[index].append(entry)
    return ledgers


CASES = build_cases()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_batch_rows_equal_single_native_environments(case: dict[str, Any]) -> None:
    rows = 3
    want = run_reference(case)
    batch = _make_batch(case, rows, 2)
    singles = [
        qrl_native.TradingEnvironment(
            case["spec"],
            case["bars"],
            case["features"],
            case["session_ids"],
            "full",
            case.get("day_ids"),
        )
        for _ in range(rows)
    ]
    reset = batch.reset(list(range(rows)), [case["seed"]] * rows)
    for row, single in enumerate(singles):
        _assert_observation_exact(_row_observation(reset, row), single.reset(case["seed"]))
        assert reset["status"][row] == STATUS_STEPPED
    _assert_observation_reference(_row_observation(reset, 0), want["reset_observation"])

    for index, action in enumerate(case["actions"]):
        columns = batch.step(_flat([action] * rows), [True] * rows)
        for row, single in enumerate(singles):
            _assert_row_matches_single(columns, row, single, action)
        if index < len(want["records"]):
            record = want["records"][index]
            if record["status"] == "refused":
                assert columns["status"][0] in (STATUS_REFUSED, STATUS_FAILED)
            else:
                assert columns["status"][0] == STATUS_STEPPED
                assert _close(columns["reward"][0], record["reward"], REWARD_TOLERANCE)
                assert columns["equity_cents"][0] == record["equity_cents"]
                assert columns["truncated"][0] is record["truncated"]
                _assert_observation_reference(_row_observation(columns, 0), record["observation"])

    ledgers = _drained_ledgers(batch, rows)
    for row, single in enumerate(singles):
        assert ledgers[row] == single.ledger(), f"ledger row {row}"
    if want["records"]:
        assert ledgers[0] == want["expected_ledger"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_rows_with_different_tapes_match_their_own_singles(case: dict[str, Any]) -> None:
    rows = 4
    actions = case["actions"]
    if not actions:
        pytest.skip("the case has no actions")
    tapes = [actions[offset:] + actions[:offset] for offset in range(rows)]
    batch = _make_batch(case, rows, 3)
    singles = [
        qrl_native.TradingEnvironment(
            case["spec"],
            case["bars"],
            case["features"],
            case["session_ids"],
            "full",
            case.get("day_ids"),
        )
        for _ in range(rows)
    ]
    batch.reset(list(range(rows)), [case["seed"] + row for row in range(rows)])
    for row, single in enumerate(singles):
        single.reset(case["seed"] + row)
    for step in range(len(actions)):
        step_actions = [tapes[row][step] for row in range(rows)]
        columns = batch.step(_flat(step_actions), [True] * rows)
        for row, single in enumerate(singles):
            _assert_row_matches_single(columns, row, single, step_actions[row])
    ledgers = _drained_ledgers(batch, rows)
    for row, single in enumerate(singles):
        assert ledgers[row] == single.ledger(), f"ledger row {row}"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_row_results_do_not_depend_on_batch_size_or_threads(case: dict[str, Any]) -> None:
    shapes = [(1, 1), (2, 1), (5, 3)]
    observed: list[list[Any]] = []
    for count, threads in shapes:
        batch = _make_batch(case, count, threads)
        batch.reset(list(range(count)), [case["seed"]] * count)
        steps = []
        for action in case["actions"]:
            columns = batch.step(_flat([action] * count), [True] * count)
            steps.append(
                (
                    columns["status"][0],
                    columns["reason"][0],
                    columns["reward"][0],
                    columns["equity_cents"][0],
                    columns["seq"][0],
                    columns["account"][0],
                )
            )
        observed.append(steps)
        assert batch.size == count
        assert batch.threads == threads
    for steps in observed[1:]:
        assert _equal(steps, observed[0])


def test_inactive_rows_are_idle_and_their_ledgers_stay_empty() -> None:
    case = CASES[0]
    batch = _make_batch(case, 3, 2)
    batch.reset([0, 1, 2], [case["seed"]] * 3)
    for action in case["actions"][:6]:
        columns = batch.step(_flat([action] * 3), [True, False, True])
        assert columns["status"][1] == STATUS_IDLE
        assert columns["decision_index"][1] == -1
    ledgers = _drained_ledgers(batch, 3)
    assert ledgers[1] == []


def test_per_row_seeds_are_recorded_in_each_snapshot() -> None:
    case = CASES[0]
    seeds = [11, 12, 13]
    batch = _make_batch(case, 3, 2)
    batch.reset([0, 1, 2], seeds)
    snapshots = batch.snapshot([0, 1, 2])
    assert [snapshot["seed"] for snapshot in snapshots] == seeds


def test_malformed_batches_raise_and_change_nothing() -> None:
    case = next(item for item in CASES if item["actions"])
    batch = _make_batch(case, 2, 2)
    batch.reset([0, 1], [case["seed"], case["seed"]])
    batch.step(_flat([case["actions"][0]] * 2), [True, True])
    before = batch.snapshot([0, 1])
    valid = [0.0, 0.0, 0.0, 0.0] * 2
    bad_steps = {
        "short matrix": (valid[:7], [True, True]),
        "long matrix": (valid + [0.0], [True, True]),
        "short mask": (valid, [True]),
        "NaN in an active row": ([0.0, 0.0, 0.0, 0.0, float("nan"), 1.0, 1.0, 1.0], [True, True]),
        "NaN in an idle row": ([0.0] * 4 + [1.0, float("nan"), 1.0, 1.0], [True, False]),
        "infinite level": ([0.0, 0.0, float("inf"), 0.0] + [0.0] * 4, [True, True]),
        "intent three": ([3.0, 1.0, 79000.0, 81000.0] + [0.0] * 4, [True, True]),
        "intent minus one": ([0.0] * 4 + [-1.0, 1.0, 79000.0, 81000.0], [True, True]),
        "fractional intent": ([0.5, 1.0, 79000.0, 81000.0] + [0.0] * 4, [True, True]),
        "payload on hold": ([0.0, 1.0, 0.0, 0.0] + [0.0] * 4, [True, True]),
        "fractional lots": ([1.0, 0.5, 79000.0, 81000.0] + [0.0] * 4, [True, True]),
        "lots beyond exact integers": (
            [1.0, 9007199254740994.0, 79000.0, 81000.0] + [0.0] * 4,
            [True, True],
        ),
    }
    for label, (actions, active) in bad_steps.items():
        with pytest.raises(ValueError):
            batch.step(actions, active)
        assert batch.snapshot([0, 1]) == before, label

    with pytest.raises(ValueError):
        batch.reset([0, 1], [1])
    with pytest.raises(ValueError):
        batch.reset([0, 0], [1, 2])
    with pytest.raises(ValueError):
        batch.reset([0, 5], [1, 2])
    with pytest.raises(ValueError):
        batch.snapshot([0, 9])
    with pytest.raises(ValueError):
        batch.restore([0], [])
    assert batch.snapshot([0, 1]) == before


def test_invalid_levels_refuse_one_row_not_the_batch() -> None:
    case = next(item for item in CASES if item["actions"])
    batch = _make_batch(case, 2, 1)
    batch.reset([0, 1], [case["seed"], case["seed"]])
    before = batch.snapshot([0, 1])
    columns = batch.step([2.0, 1.0, 0.0, 81000.0] + [0.0] * 4, [True, False])
    assert columns["status"][0] == STATUS_REFUSED
    assert columns["reason"][0] == REASON_INVALID_ACTION
    assert columns["status"][1] == STATUS_IDLE
    assert batch.snapshot([0, 1]) == before


def test_snapshot_and_restore_continue_the_same_episodes() -> None:
    case = next(item for item in CASES if len(item["actions"]) >= 8)
    rows = 3
    actions = case["actions"]
    tapes = [actions[offset:] + actions[:offset] for offset in range(rows)]
    uninterrupted = _make_batch(case, rows, 2)
    original = _make_batch(case, rows, 2)
    for batch in (uninterrupted, original):
        batch.reset(list(range(rows)), [case["seed"]] * rows)
    half = len(actions) // 2
    for step in range(half):
        step_actions = [tapes[row][step] for row in range(rows)]
        uninterrupted.step(_flat(step_actions), [True] * rows)
        original.step(_flat(step_actions), [True] * rows)
    snapshots = original.snapshot(list(range(rows)))

    restored = _make_batch(case, rows, 1)
    restored.restore(list(range(rows)), snapshots)
    assert _equal(restored.snapshot(list(range(rows))), snapshots)
    for step in range(half, len(actions)):
        step_actions = [tapes[row][step] for row in range(rows)]
        want = uninterrupted.step(_flat(step_actions), [True] * rows)
        got = restored.step(_flat(step_actions), [True] * rows)
        assert _equal(got, want), f"step {step}"


def test_corrupt_snapshots_refuse_the_whole_restore() -> None:
    case = next(item for item in CASES if len(item["actions"]) >= 4)
    rows = 2
    source = _make_batch(case, rows, 1)
    source.reset(list(range(rows)), [case["seed"]] * rows)
    for action in case["actions"][:3]:
        source.step(_flat([action] * rows), [True] * rows)
    good = source.snapshot(list(range(rows)))

    target = _make_batch(case, rows, 2)
    target.reset(list(range(rows)), [case["seed"] + 1] * rows)
    before = target.snapshot(list(range(rows)))

    bad_index = copy.deepcopy(good)
    bad_index[1]["decision_index"] += 1
    with pytest.raises(ValueError):
        target.restore(list(range(rows)), bad_index)
    assert target.snapshot(list(range(rows))) == before

    bad_version = copy.deepcopy(good)
    bad_version[0]["semantics_version"] = "native-environment.v0"
    with pytest.raises(ValueError):
        target.restore(list(range(rows)), bad_version)
    assert target.snapshot(list(range(rows))) == before

    target.restore(list(range(rows)), good)
    assert target.snapshot(list(range(rows))) == good


def test_drained_events_survive_resets_and_are_delivered_once() -> None:
    case = next(item for item in CASES if len(item["actions"]) >= 6)
    actions = case["actions"]
    batch = _make_batch(case, 2, 2)
    batch.reset([0, 1], [case["seed"]] * 2)
    lone = qrl_native.TradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        case["session_ids"],
        "full",
        case.get("day_ids"),
    )
    lone.reset(case["seed"])
    for action in actions[:4]:
        batch.step(_flat([action, action]), [True, True])
        _single_step(lone, action)
    first = _drained_ledgers(batch, 2)
    assert first[0] == lone.ledger()
    assert batch.drain_events() == []
    for action in actions[4:]:
        batch.step(_flat([action, action]), [True, True])
        _single_step(lone, action)
    pending_0 = lone.ledger()[len(first[0]) :]
    batch.reset([0, 1], [case["seed"] + 1, case["seed"] + 2])
    second = batch.drain_events()
    archived_0 = []
    for event in second:
        if event["env_index"] == 0:
            entry = dict(event)
            entry.pop("env_index")
            archived_0.append(entry)
    assert archived_0 == pending_0


def test_closed_batch_refuses_rows_and_keeps_snapshots_and_events() -> None:
    case = next(item for item in CASES if item["actions"])
    batch = _make_batch(case, 2, 1)
    batch.reset([0, 1], [case["seed"], case["seed"]])
    batch.step(_flat([case["actions"][0]] * 2), [True, True])
    batch.close()
    reset = batch.reset([0, 1], [case["seed"], case["seed"]])
    assert reset["status"] == [STATUS_REFUSED, STATUS_REFUSED]
    assert reset["reason"] == [REASON_NOT_READY, REASON_NOT_READY]
    columns = batch.step(_flat([{"kind": "hold"}] * 2), [True, True])
    assert columns["status"] == [STATUS_REFUSED, STATUS_REFUSED]
    with pytest.raises(RuntimeError):
        batch.snapshot([0, 1])
    assert batch.drain_events()


_DIAGNOSTIC_LEVELS = ("full", "standard", "benchmark")


def _case_named(name: str) -> dict[str, Any]:
    return next(item for item in CASES if item["name"] == name)


def _batch_at(case: dict[str, Any], count: int, level: str) -> Any:
    return qrl_native.BatchTradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        count,
        1,
        case["session_ids"],
        level,
        case.get("day_ids"),
    )


def _hold_rows(count: int) -> list[float]:
    return [0.0] * (4 * count)


@pytest.mark.parametrize("level", _DIAGNOSTIC_LEVELS)
def test_each_diagnostics_level_reports_its_evidence(level: str) -> None:
    case = _case_named("long_round_trip_wide_target")
    single = qrl_native.TradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        case["session_ids"],
        level,
        case.get("day_ids"),
    )
    single.reset(3)
    batch = _batch_at(case, 1, level)
    assert batch.reset([0], [3])["status"] == [STATUS_STEPPED]
    parts_seen = False
    delta_seen = False
    for _ in range(len(case["bars"]) - 1):
        transition = single.step({"kind": "hold"})
        columns = batch.step(_hold_rows(1), [True])
        assert columns["reward"][0] == transition["reward"]
        assert columns["diagnostics"] == [], "no detail mask, so no sparse diagnostics"
        parts_seen |= bool(transition["reward_parts"])
        delta_seen |= bool(transition["ledger_delta"])
        if level == "standard":
            assert transition["ledger_delta"] == []
        if level == "benchmark":
            assert transition["reward_parts"] == {}
            assert transition["ledger_delta"] == []
    if level == "full":
        assert parts_seen and delta_seen
    elif level == "standard":
        assert parts_seen and not delta_seen
    else:
        assert not parts_seen and not delta_seen


def test_detail_mask_returns_sparse_diagnostics_equal_to_the_full_level() -> None:
    case = _case_named("long_round_trip_wide_target")
    full = _batch_at(case, 2, "full")
    sparse = _batch_at(case, 2, "benchmark")
    full.reset([0, 1], [3, 4])
    sparse.reset([0, 1], [3, 4])
    for _ in range(6):
        want = full.step(_hold_rows(2), [True, True], [True, True])
        got = sparse.step(_hold_rows(2), [True, True], [True, False])
        assert got["reward"] == want["reward"]
        assert got["equity_cents"] == want["equity_cents"]
        assert [entry["row"] for entry in got["diagnostics"]] == [0]
        assert got["diagnostics"][0] == want["diagnostics"][0]
    with pytest.raises(ValueError):
        sparse.step(_hold_rows(2), [True, True], [True])
