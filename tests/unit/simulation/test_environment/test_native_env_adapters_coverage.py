"""Coverage of simulation.environment.native_env_adapters with a stub qrl_native module.

The stub stands in for the single and batch TradingEnvironment bindings, so the adapter logic (intent
encoding, refusal replacement, auto-reset and the Gymnasium and SB3 surfaces) runs without the
extension. Real-binding parity is covered by tests/unit/native_environment.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest
from gymnasium.vector import AutoresetMode

from simulation.environment import native_env_adapters as adapters
from simulation.environment.native_env_adapters import (
    HOLD_ROW,
    NativeGymVectorEnv,
    NativeTradingEnv,
    NativeVecEnv,
    encode_intent,
    flatten_observation,
    observation_dimension,
)

SPEC: dict[str, Any] = {"obs_window": 2, "feature_width": 3}
BARS: list[dict[str, Any]] = [{"time_ns": 1}, {"time_ns": 2}]
FEATURES: list[list[float | None]] = [[1.0, None, 2.0], [1.5, 2.5, None]]
TABLE: list[dict[str, Any]] = [
    {"kind": "hold"},
    {"kind": "enter", "side": "buy", "lots": 1.0, "stop_ticks": 10.0, "target_ticks": 20.0},
]
ENTER_ROW = (1.0, 1.0, 10.0, 20.0)
DIM = 14  # window 2 x width 3, plus window mask 2, plus account 6


def _observation(seq_value: float = 0.0) -> dict[str, Any]:
    """Return one binding observation dict."""
    return {"seq": [seq_value] * 6, "seq_mask": [1.0, 0.0], "account": [0.1] * 6}


def _transition(**overrides: Any) -> dict[str, Any]:
    """Return one single-environment transition dict."""
    base: dict[str, Any] = {
        "terminated": False,
        "truncated": False,
        "equity_cents": 10_000_000,  # money units: 100_000 cents
        "decision_index": 3,
        "breach": None,
        "reward_parts": {"pnl": 1.0},
        "observation": _observation(),
        "reward": 0.5,
    }
    base.update(overrides)
    return base


def _columns(
    count: int,
    *,
    status: list[int] | None = None,
    reason: list[int] | None = None,
    terminated: list[bool] | None = None,
    truncated: list[bool] | None = None,
    seq_value: float = 0.0,
) -> dict[str, Any]:
    """Return a columnar batch output for ``count`` rows."""
    return {
        "status": [adapters.STATUS_STEPPED] * count if status is None else status,
        "reason": [0] * count if reason is None else reason,
        "decision_index": [0] * count,
        "seq": [[seq_value] * 6 for _ in range(count)],
        "seq_mask": [[1.0, 0.0] for _ in range(count)],
        "account": [[0.1] * 6 for _ in range(count)],
        "reward": [0.5] * count,
        "terminated": [False] * count if terminated is None else terminated,
        "truncated": [False] * count if truncated is None else truncated,
        "equity_cents": [10_000_000] * count,  # money units
        "breach": [None] * count,
    }


class _FakeEnv:
    """Stands in for one qrl_native.TradingEnvironment."""

    def __init__(self, args: tuple[Any, ...]) -> None:
        self.args = args
        self.resets: list[int] = []
        self.steps: list[Any] = []
        self.step_errors: list[str] = []
        self.transition: dict[str, Any] = _transition()
        self.reset_observation = _observation(seq_value=4.0)
        self.closed = False

    def reset(self, seed: int) -> dict[str, Any]:
        """Record the episode seed and return the reset observation."""
        self.resets.append(seed)
        return self.reset_observation

    def step(self, action: Any) -> dict[str, Any]:
        """Record the action; raise the next queued error if any."""
        self.steps.append(action)
        if self.step_errors:
            raise ValueError(self.step_errors.pop(0))
        return self.transition

    def close(self) -> None:
        """Record the close."""
        self.closed = True


class _FakeBatch:
    """Stands in for one qrl_native.BatchTradingEnvironment."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.step_calls: list[tuple[list[float], list[bool]]] = []
        self.reset_calls: list[tuple[list[int], list[int]]] = []
        self.step_queue: list[dict[str, Any]] = []
        self.reset_queue: list[dict[str, Any]] = []
        self.drains = 0
        self.closed = False

    def step(self, flat: Any, mask: Any) -> dict[str, Any]:
        """Record the flat action row and mask; return the next queued output or a default."""
        self.step_calls.append((list(flat), list(mask)))
        return self.step_queue.pop(0) if self.step_queue else _columns(len(mask))

    def drain_events(self) -> None:
        """Record a drain."""
        self.drains += 1

    def reset(self, rows: Any, seeds: Any) -> dict[str, Any]:
        """Record the reset rows and seeds; return the next queued output or a default."""
        self.reset_calls.append((list(rows), list(seeds)))
        return self.reset_queue.pop(0) if self.reset_queue else _columns(len(rows))

    def close(self) -> None:
        """Record the close."""
        self.closed = True


class _NativeStub:
    """Installs a fake qrl_native module and keeps the bindings it creates."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.envs: list[_FakeEnv] = []
        self.batches: list[_FakeBatch] = []
        module = types.ModuleType("qrl_native")
        module.TradingEnvironment = self._make_env  # type: ignore[attr-defined]
        module.BatchTradingEnvironment = self._make_batch  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "qrl_native", module)

    def _make_env(
        self,
        spec: Any,
        bars: Any,
        features: Any,
        session_ids: Any,
        diagnostics: str,
    ) -> _FakeEnv:
        """Create and keep one single-environment binding."""
        env = _FakeEnv((spec, bars, features, session_ids, diagnostics))
        self.envs.append(env)
        return env

    def _make_batch(
        self,
        spec: Any,
        bars: Any,
        features: Any,
        count: int,
        threads: int,
        session_ids: Any,
        diagnostics: str,
    ) -> _FakeBatch:
        """Create and keep one batch binding."""
        batch = _FakeBatch(count)
        self.batches.append(batch)
        return batch


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> _NativeStub:
    """Install the stub qrl_native module."""
    return _NativeStub(monkeypatch)


def _single(**overrides: Any) -> NativeTradingEnv:
    """Build a single-row adapter over the shared fixture data."""
    return NativeTradingEnv(
        spec=SPEC,
        bars=BARS,
        features=FEATURES,
        action_table=overrides.pop("action_table", TABLE),
        **overrides,
    )


def _batch(count: int = 2, **overrides: Any) -> NativeGymVectorEnv:
    """Build a Gymnasium vector adapter over the shared fixture data."""
    return NativeGymVectorEnv(
        spec=SPEC,
        bars=BARS,
        features=FEATURES,
        action_table=TABLE,
        count=count,
        **overrides,
    )


def _vec(count: int = 2, **overrides: Any) -> NativeVecEnv:
    """Build an SB3 VecEnv adapter over the shared fixture data."""
    return NativeVecEnv(
        spec=SPEC,
        bars=BARS,
        features=FEATURES,
        action_table=TABLE,
        count=count,
        **overrides,
    )


def test_observation_dimension_counts_window_mask_and_account() -> None:
    """The flat length is window x width plus the window mask and six account coordinates."""
    assert observation_dimension(SPEC) == DIM
    assert observation_dimension({**SPEC, "feature_validity_channels": True}) == 20


def test_row_seed_is_deterministic_per_row_and_episode() -> None:
    """A row's episode seed depends on the base seed, row and episode count."""
    assert adapters._row_seed(7, 0, 0) == 7
    assert adapters._row_seed(7, 2, 3) == 7 + 2 * 1_000_003 + 3


def test_native_module_is_imported_by_name(native: _NativeStub) -> None:
    """The lazy accessor returns the installed qrl_native module."""
    assert adapters._native() is sys.modules["qrl_native"]


def test_encode_intent_maps_hold_and_entries_to_action_rows() -> None:
    """Hold encodes to zeros; buy and sell encode their side code, lots and tick levels."""
    assert encode_intent({"kind": "hold"}) == HOLD_ROW
    assert encode_intent(TABLE[1]) == ENTER_ROW
    sell = {"kind": "enter", "side": "sell", "lots": 2, "stop_ticks": 5, "target_ticks": 7}
    assert encode_intent(sell) == (2.0, 2.0, 5.0, 7.0)


@pytest.mark.parametrize(
    ("intent", "match"),
    [
        ({"kind": "close"}, "unknown intent kind"),
        ({}, "unknown intent kind"),
        (
            {"kind": "enter", "side": "long", "lots": 1, "stop_ticks": 1, "target_ticks": 1},
            "unknown side",
        ),
        ({"kind": "enter", "lots": 1, "stop_ticks": 1, "target_ticks": 1}, "unknown side"),
    ],
    ids=["unknown-kind", "missing-kind", "unknown-side", "missing-side"],
)
def test_encode_intent_refuses_unknown_kinds_and_sides(intent: dict[str, Any], match: str) -> None:
    """An unknown kind or side is refused rather than encoded."""
    with pytest.raises(ValueError, match=match):
        encode_intent(intent)


def test_validated_table_copies_each_intent_and_refuses_bad_tables() -> None:
    """The table is copied, and an empty table or an invalid intent is refused."""
    table = adapters._validated_table(TABLE)

    assert table == TABLE
    assert table[0] is not TABLE[0]
    with pytest.raises(ValueError, match="at least one intent"):
        adapters._validated_table([])
    with pytest.raises(ValueError, match="unknown intent kind"):
        adapters._validated_table([{"kind": "flip"}])


def test_flatten_observation_concatenates_window_mask_and_account() -> None:
    """The flat observation is float32 with window, then mask, then account."""
    flat = flatten_observation(
        {"seq": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "seq_mask": [1.0, 0.0], "account": [0.0] * 6}
    )

    assert flat.dtype == np.float32
    assert flat.shape == (DIM,)
    assert flat[6:8].tolist() == [1.0, 0.0]


def test_require_rows_raises_for_failed_rows_and_unexplained_refusals() -> None:
    """Failed rows always raise; refusals raise unless their reason is an invalid intent."""
    adapters._require_rows(
        [adapters.STATUS_STEPPED, adapters.STATUS_REFUSED],
        "step",
        [0, adapters.REASON_INVALID_ACTION],
    )
    with pytest.raises(RuntimeError, match=r"rows \[1\] failed during step"):
        adapters._require_rows([adapters.STATUS_STEPPED, adapters.STATUS_FAILED], "step")
    with pytest.raises(RuntimeError, match=r"rows \[0\] refused step"):
        adapters._require_rows([adapters.STATUS_REFUSED], "step")
    with pytest.raises(RuntimeError, match=r"rows \[0\] refused step"):
        adapters._require_rows([adapters.STATUS_REFUSED], "step", [0])


def test_step_rows_replaces_refused_entries_with_holds_and_drains_events() -> None:
    """A refused entry is replayed as a hold; the replayed row replaces the refused one."""
    batch = _FakeBatch(2)
    batch.step_queue.append(
        _columns(
            2,
            status=[adapters.STATUS_STEPPED, adapters.STATUS_REFUSED],
            reason=[0, adapters.REASON_INVALID_ACTION],
        )
    )

    columns, refused = adapters._step_rows(batch, [ENTER_ROW, ENTER_ROW])

    assert refused == [1]
    assert batch.step_calls[0] == ([*ENTER_ROW, *ENTER_ROW], [True, True])
    assert batch.step_calls[1] == ([*ENTER_ROW, *HOLD_ROW], [False, True])
    assert columns["status"][1] == adapters.STATUS_STEPPED
    assert batch.drains == 1


def test_step_rows_without_refusals_steps_the_batch_once() -> None:
    """With no refusal the batch is stepped once and nothing is replayed."""
    batch = _FakeBatch(1)

    columns, refused = adapters._step_rows(batch, [HOLD_ROW])

    assert refused == []
    assert len(batch.step_calls) == 1
    assert batch.drains == 1
    assert columns["reward"] == [0.5]


def test_step_rows_raises_for_a_failed_row() -> None:
    """A failed row in the first step raises and does not drain."""
    batch = _FakeBatch(1)
    batch.step_queue.append(_columns(1, status=[adapters.STATUS_FAILED]))

    with pytest.raises(RuntimeError, match="failed during step"):
        adapters._step_rows(batch, [HOLD_ROW])


def test_refused_replay_of_a_hold_is_an_error() -> None:
    """If the replayed hold is itself refused, the step raises."""
    batch = _FakeBatch(1)
    batch.step_queue.append(
        _columns(1, status=[adapters.STATUS_REFUSED], reason=[adapters.REASON_INVALID_ACTION])
    )
    batch.step_queue.append(_columns(1, status=[adapters.STATUS_REFUSED], reason=[0]))

    with pytest.raises(RuntimeError, match="refused step"):
        adapters._step_rows(batch, [ENTER_ROW])


def test_single_env_builds_the_binding_and_the_spaces(native: _NativeStub) -> None:
    """The single-row adapter passes its data to the binding and exposes matching spaces."""
    env = _single()

    spec, bars, features, session_ids, diagnostics = native.envs[0].args
    assert spec == SPEC
    assert bars == BARS
    assert features == FEATURES
    assert session_ids is None
    assert diagnostics == "standard"
    assert env.observation_space.shape == (DIM,)
    discrete: Any = env.action_space
    assert discrete.n == 2


def test_single_env_refuses_an_empty_table_at_construction(native: _NativeStub) -> None:
    """An empty action table is refused before the binding is created."""
    with pytest.raises(ValueError, match="at least one intent"):
        _single(action_table=[])
    assert native.envs == []


def test_single_env_reset_uses_the_given_seed_or_draws_one(native: _NativeStub) -> None:
    """An explicit seed is used as the episode seed; without one a seed is drawn."""
    env = _single()

    obs, info = env.reset(seed=5)
    assert obs.shape == (DIM,)
    assert obs.dtype == np.float32
    assert info == {"episode_seed": 5}
    assert native.envs[0].resets == [5]

    _, drawn = env.reset()
    assert 0 <= drawn["episode_seed"] < 2**31 - 1
    assert native.envs[0].resets[-1] == drawn["episode_seed"]


def test_single_env_step_returns_the_gymnasium_tuple(native: _NativeStub) -> None:
    """A step encodes the table intent and returns observation, reward, flags and info."""
    env = _single()
    env.reset(seed=1)

    obs, reward, terminated, truncated, info = env.step(1)

    assert native.envs[0].steps == [TABLE[1]]
    assert obs.shape == (DIM,)
    assert reward == 0.5
    assert terminated is False
    assert truncated is False
    assert info == {
        "equity_cents": 100_000,
        "decision_index": 3,
        "breach": None,
        "reward_parts": {"pnl": 1.0},
        "action_refused": False,
    }


@pytest.mark.parametrize("action", [-1, 2])
def test_single_env_refuses_actions_outside_the_table(native: _NativeStub, action: int) -> None:
    """An action outside the table is refused before it reaches the binding."""
    env = _single()

    with pytest.raises(ValueError, match="outside the action table"):
        env.step(action)
    assert native.envs[0].steps == []


def test_single_env_replaces_an_invalid_entry_with_a_hold(native: _NativeStub) -> None:
    """An entry the kernel refuses as invalid is replayed as a hold and reported."""
    env = _single()
    native.envs[0].step_errors.append("invalid action: a position is open")

    _, _, _, _, info = env.step(1)

    assert native.envs[0].steps == [TABLE[1], {"kind": "hold"}]
    assert info["action_refused"] is True


def test_single_env_reraises_other_kernel_errors(native: _NativeStub) -> None:
    """Kernel errors that are not invalid-intent refusals propagate unchanged."""
    env = _single()
    native.envs[0].step_errors.append("bar index corrupt")

    with pytest.raises(ValueError, match="bar index corrupt"):
        env.step(0)


@pytest.mark.parametrize(
    ("terminated", "truncated", "expected_truncated"),
    [(False, True, True), (True, True, False), (True, False, False)],
    ids=["truncation-only", "terminated-wins", "terminated-only"],
)
def test_single_env_never_reports_truncation_alongside_termination(
    native: _NativeStub, terminated: bool, truncated: bool, expected_truncated: bool
) -> None:
    """A terminated episode is never also reported as truncated."""
    env = _single()
    native.envs[0].transition = _transition(terminated=terminated, truncated=truncated)

    _, _, term, trunc, _ = env.step(0)

    assert term is terminated
    assert trunc is expected_truncated


def test_single_env_close_ends_the_binding(native: _NativeStub) -> None:
    """Closing the adapter closes its binding."""
    env = _single()
    env.close()
    assert native.envs[0].closed is True


def test_gym_vector_builds_the_batch_and_the_batched_spaces(native: _NativeStub) -> None:
    """The vector adapter creates one batch of the requested size with batched spaces."""
    env = _batch(count=2, threads=3, base_seed=9)

    assert native.batches[0].count == 2
    assert env.num_envs == 2
    assert env.single_observation_space.shape == (DIM,)
    assert env.observation_space.shape == (2, DIM)
    assert env.action_space.shape == (2,)
    assert env.autoreset_mode == AutoresetMode.SAME_STEP


def test_gym_vector_refuses_an_empty_table_at_construction(native: _NativeStub) -> None:
    """An empty table is refused before the batch is created."""
    with pytest.raises(ValueError, match="at least one intent"):
        NativeGymVectorEnv(spec=SPEC, bars=BARS, features=FEATURES, action_table=[], count=1)
    assert native.batches == []


def test_gym_vector_reset_seeds_each_row_from_the_base_seed(native: _NativeStub) -> None:
    """Every row is reset with a seed derived from the base seed; a later reset keeps the base."""
    env = _batch(count=2)

    obs, info = env.reset(seed=4)
    batch = native.batches[0]
    assert obs.shape == (2, DIM)
    assert info == {}
    assert batch.reset_calls == [
        ([0, 1], [adapters._row_seed(4, 0, 0), adapters._row_seed(4, 1, 0)])
    ]

    env.reset()
    assert batch.reset_calls[-1][1] == [adapters._row_seed(4, 0, 0), adapters._row_seed(4, 1, 0)]


def test_gym_vector_step_refuses_wrong_counts_and_out_of_table_actions(
    native: _NativeStub,
) -> None:
    """The vector step checks the action count and every action index before stepping."""
    env = _batch(count=2)

    with pytest.raises(ValueError, match="expected 2 actions, got 1"):
        env.step(np.array([0]))
    with pytest.raises(ValueError, match="outside the action table"):
        env.step(np.array([0, 2]))
    with pytest.raises(ValueError, match="outside the action table"):
        env.step(np.array([-1, 0]))
    assert native.batches[0].step_calls == []


def test_gym_vector_step_returns_batch_arrays_without_resetting_running_rows(
    native: _NativeStub,
) -> None:
    """With no finished rows the step returns the batch arrays and performs no reset."""
    env = _batch(count=2)

    obs, rewards, terminations, truncations, infos = env.step(np.array([0, 1]))

    batch = native.batches[0]
    assert batch.step_calls[0] == ([*HOLD_ROW, *ENTER_ROW], [True, True])
    assert obs.shape == (2, DIM)
    assert rewards.tolist() == [0.5, 0.5]
    assert terminations.tolist() == [False, False]
    assert truncations.tolist() == [False, False]
    assert batch.reset_calls == []
    assert batch.drains == 1
    assert "equity_cents" in infos
    assert "final_obs" not in infos


def test_gym_vector_autoresets_finished_rows_and_reports_the_final_observation(
    native: _NativeStub,
) -> None:
    """A finished row keeps its terminal observation in final_obs and starts a new episode."""
    env = _batch(count=2, base_seed=3)
    env.reset(seed=3)
    batch = native.batches[0]
    batch.step_queue.append(
        _columns(2, terminated=[False, True], truncated=[False, False], seq_value=1.0)
    )
    batch.reset_queue.append(_columns(1, seq_value=9.0))

    obs, _rewards, terminations, truncations, infos = env.step(np.array([0, 0]))

    assert terminations.tolist() == [False, True]
    assert truncations.tolist() == [False, False]
    assert obs[0].tolist()[:6] == [1.0] * 6
    assert obs[1].tolist()[:6] == [9.0] * 6
    # reset_calls[0] is the initial reset(seed=3) over every row; the autoreset is the last call.
    assert batch.reset_calls[-1] == ([1], [adapters._row_seed(3, 1, 1)])
    assert "final_obs" in infos


def test_gym_vector_truncation_is_reported_only_without_termination(
    native: _NativeStub,
) -> None:
    """A row that is both terminated and truncated is reported as terminated only."""
    env = _batch(count=2)
    batch = native.batches[0]
    batch.step_queue.append(_columns(2, terminated=[True, False], truncated=[True, True]))

    _, _, terminations, truncations, _ = env.step(np.array([0, 0]))

    assert terminations.tolist() == [True, False]
    assert truncations.tolist() == [False, True]


def test_gym_vector_turns_refused_entries_into_holds(native: _NativeStub) -> None:
    """A refused entry in one row is replayed as a hold in the batch step."""
    env = _batch(count=2)
    batch = native.batches[0]
    batch.step_queue.append(
        _columns(
            2,
            status=[adapters.STATUS_STEPPED, adapters.STATUS_REFUSED],
            reason=[0, adapters.REASON_INVALID_ACTION],
        )
    )

    _, _, _, _, infos = env.step(np.array([1, 1]))

    assert batch.step_calls[1] == ([*ENTER_ROW, *HOLD_ROW], [False, True])
    assert "action_refused" in infos


def test_gym_vector_auto_reset_failure_raises(native: _NativeStub) -> None:
    """A row that fails while resetting raises instead of being reported as done."""
    env = _batch(count=2)
    batch = native.batches[0]
    batch.step_queue.append(_columns(2, terminated=[True, False]))
    batch.reset_queue.append(_columns(1, status=[adapters.STATUS_FAILED]))

    with pytest.raises(RuntimeError, match="failed during auto-reset"):
        env.step(np.array([0, 0]))


def test_gym_vector_close_closes_the_batch(native: _NativeStub) -> None:
    """Closing the vector adapter closes its batch."""
    env = _batch(count=2)
    env.close()
    assert native.batches[0].closed is True


def test_vec_env_builds_the_batch_and_the_sb3_spaces(native: _NativeStub) -> None:
    """The SB3 adapter creates one batch of the requested size with per-row spaces."""
    env = _vec(count=3, base_seed=1)

    assert env.num_envs == 3
    assert env.observation_space.shape == (DIM,)
    discrete: Any = env.action_space
    assert discrete.n == 2
    assert native.batches[0].count == 3


def test_vec_env_reset_returns_one_observation_per_row(native: _NativeStub) -> None:
    """The SB3 reset seeds every row from the base seed and returns one observation per row."""
    env = _vec(count=2, base_seed=5)

    obs = env.reset()

    assert obs.shape == (2, DIM)
    assert native.batches[0].reset_calls == [
        ([0, 1], [adapters._row_seed(5, 0, 0), adapters._row_seed(5, 1, 0)])
    ]


def test_vec_env_step_wait_requires_a_pending_action(native: _NativeStub) -> None:
    """Calling step_wait without step_async is refused."""
    env = _vec(count=1)

    with pytest.raises(RuntimeError, match="before step_async"):
        env.step_wait()


def test_vec_env_steps_the_pending_actions_and_reports_each_row(native: _NativeStub) -> None:
    """The pending actions are stepped; each row gets an info dict and no terminal fields."""
    env = _vec(count=2)

    env.step_async(np.array([1, 0]))
    obs, rewards, done, infos = env.step_wait()

    batch = native.batches[0]
    assert batch.step_calls[0] == ([*ENTER_ROW, *HOLD_ROW], [True, True])
    assert obs.shape == (2, DIM)
    assert rewards.tolist() == [0.5, 0.5]
    assert done.tolist() == [False, False]
    assert len(infos) == 2
    assert infos[0]["action_refused"] is False
    assert "terminal_observation" not in infos[0]
    assert env._pending is None
    assert batch.reset_calls == []


def test_vec_env_refused_entry_is_held_and_reported(native: _NativeStub) -> None:
    """A refused entry is replayed as a hold and reported on its row only."""
    env = _vec(count=2)
    batch = native.batches[0]
    batch.step_queue.append(
        _columns(
            2,
            status=[adapters.STATUS_STEPPED, adapters.STATUS_REFUSED],
            reason=[0, adapters.REASON_INVALID_ACTION],
        )
    )

    env.step_async(np.array([1, 1]))
    _, _, _, infos = env.step_wait()

    assert batch.step_calls[1][0] == [*ENTER_ROW, *HOLD_ROW]
    assert infos[1]["action_refused"] is True
    assert infos[0]["action_refused"] is False


def test_vec_env_finished_rows_carry_terminal_observation_and_reset(native: _NativeStub) -> None:
    """A finished row exposes its terminal observation and TimeLimit flag, then resets."""
    env = _vec(count=2, base_seed=2)
    batch = native.batches[0]
    batch.step_queue.append(
        _columns(2, terminated=[False, True], truncated=[True, True], seq_value=1.0)
    )
    batch.reset_queue.append(_columns(2, seq_value=9.0))

    env.step_async(np.array([0, 0]))
    obs, _rewards, done, infos = env.step_wait()

    assert done.tolist() == [True, True]
    assert infos[0]["TimeLimit.truncated"] is True
    assert infos[1]["TimeLimit.truncated"] is False
    assert infos[0]["terminal_observation"].tolist()[:6] == [1.0] * 6
    assert obs[0].tolist()[:6] == [9.0] * 6
    assert batch.reset_calls == [
        ([0, 1], [adapters._row_seed(2, 0, 1), adapters._row_seed(2, 1, 1)])
    ]


def test_vec_env_auto_reset_failure_raises(native: _NativeStub) -> None:
    """A row that fails while auto-resetting raises from step_wait."""
    env = _vec(count=1)
    batch = native.batches[0]
    batch.step_queue.append(_columns(1, terminated=[True]))
    batch.reset_queue.append(_columns(1, status=[adapters.STATUS_FAILED]))

    env.step_async(np.array([0]))
    with pytest.raises(RuntimeError, match="failed during auto-reset"):
        env.step_wait()


def test_vec_env_attribute_and_method_surfaces_are_explicit(native: _NativeStub) -> None:
    """Only render_mode is readable per row; attribute writes and method calls are refused."""
    env = _vec(count=2)

    assert env.get_attr("render_mode") == [None, None]
    assert env.env_is_wrapped(object) == [False, False]
    with pytest.raises(NotImplementedError):
        env.get_attr("bars")
    with pytest.raises(NotImplementedError):
        env.set_attr("render_mode", "human")
    with pytest.raises(NotImplementedError):
        env.env_method("reset")


def test_vec_env_require_applies_the_module_rule() -> None:
    """The static check passes stepped and invalid-intent rows and raises for the rest."""
    NativeVecEnv._require([adapters.STATUS_STEPPED], "step")
    NativeVecEnv._require([adapters.STATUS_REFUSED], "step", [adapters.REASON_INVALID_ACTION])
    with pytest.raises(RuntimeError, match="refused step"):
        NativeVecEnv._require([adapters.STATUS_REFUSED], "step")
    with pytest.raises(RuntimeError, match="failed during step"):
        NativeVecEnv._require([adapters.STATUS_FAILED], "step")


def test_vec_env_close_closes_the_batch(native: _NativeStub) -> None:
    """Closing the SB3 adapter closes its batch."""
    env = _vec(count=1)
    env.close()
    assert native.batches[0].closed is True
