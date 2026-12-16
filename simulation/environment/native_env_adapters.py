"""Gymnasium and Stable-Baselines3 adapters over the native trading environment.

NATIVE-ENVIRONMENT item 10 and BATCHED-ENVIRONMENT item 5 share this module: one observation
flattening, one explicit action table and one auto-reset rule serve the single-row Gymnasium
environment, the Gymnasium ``VectorEnv`` and the SB3 ``VecEnv`` over the native batch.

Contract:

- Observation: the sequence window (``obs_window x observed_width``, row-major), then the window
  mask (``obs_window``), then the account coordinates: six for account-state-v1, 28 for account-state-v2. ``observed_width`` doubles the
  feature width when ``feature_validity_channels`` is set. The entry-state one-hot is not appended:
  the native kernel has no entry state machine.
- Actions: an integer index into an explicit table of intents, each ``{"kind": "hold"}`` or
  ``{"kind": "enter", "side", "lots", "stop_ticks", "target_ticks"}``. Discrete(20) decoding and
  sizing are not part of the native kernel; a caller supplies the table.
- Refused intents: an entry while a position is open is refused by the kernel and leaves the row
  unchanged. The adapter then applies a hold on that row for the same step and reports
  ``info["action_refused"]``; it never raises for this case, so a learner cannot crash the run.
- Termination: a breach latch sets ``terminated``. The last bar sets ``truncated`` (Gymnasium) and
  ``TimeLimit.truncated`` (SB3), and never ``terminated`` at the same time.
- SB3 auto-reset: a finished row returns its terminal observation in ``info["terminal_observation"]``
  and is reset with a deterministic per-row seed before the next step. A failed row raises; it is not
  reported as a termination.
- Gymnasium vector auto-reset (``SAME_STEP``): a finished row returns its terminal observation in
  ``info["final_obs"]`` and the observation of its new episode in the batch observation.
- Events: the batch keeps the ledger entries of a replaced episode until they are drained, so the
  adapters drain them after every step. The adapters expose no events, and draining keeps the
  batch's archive bounded over long runs.

``qrl_native`` is imported lazily, as ``simulation/environment/native_feature_block.py`` does.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy as np
from gymnasium import Env, spaces
from gymnasium.vector import AutoresetMode
from gymnasium.vector import VectorEnv as GymVectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from simulation.environment.native_facade import MONEY_UNITS_PER_CENT

ACCOUNT_WIDTH = 6
# account-state-v2 coordinates (``ACCOUNT_V2_WIDTH`` in the kernel): the v2 spec carries ``account_v2``.
ACCOUNT_V2_WIDTH = 28
STATUS_STEPPED = 1
STATUS_REFUSED = 2
STATUS_FAILED = 3
REASON_INVALID_ACTION = 3
_SEED_STRIDE = 1_000_003
_SIDE_CODES = {"buy": 1.0, "sell": 2.0}
HOLD_ROW = (0.0, 0.0, 0.0, 0.0)
# Per-row columns of a batch step; ``diagnostics`` is sparse and not indexed by row.
_ROW_COLUMNS = (
    "status",
    "reason",
    "decision_index",
    "seq",
    "seq_mask",
    "account",
    "reward",
    "terminated",
    "truncated",
    "equity_cents",
    "breach",
)


def _row_seed(base_seed: int, row: int, episode: int) -> int:
    """Deterministic episode seed of a row for its current episode.

    Args:
        base_seed: Base seed of the batch.
        row: Row index.
        episode: Number of episodes the row has finished.

    Returns:
        Seed derived from the base seed, the row and its episode count.
    """
    return base_seed + row * _SEED_STRIDE + episode


def _require_rows(
    statuses: Sequence[int], operation: str, reasons: Sequence[int] | None = None
) -> None:
    """Raises for a failed row, and for a refused row unless its reason is an invalid intent.

    Args:
        statuses: Status code per row.
        operation: Name of the operation for the error message.
        reasons: Reason code per row. When given, invalid-intent refusals pass because the
            caller replaces them with holds.

    Raises:
        RuntimeError: If a row failed or was refused for another reason.
    """
    failed = [row for row, status in enumerate(statuses) if int(status) == STATUS_FAILED]
    if failed:
        raise RuntimeError(f"native environment rows {failed} failed during {operation}")
    refused = [
        row
        for row, status in enumerate(statuses)
        if int(status) == STATUS_REFUSED
        and (reasons is None or int(reasons[row]) != REASON_INVALID_ACTION)
    ]
    if refused:
        raise RuntimeError(f"native environment rows {refused} refused {operation}")


def _step_rows(
    batch: Any, chosen: Sequence[tuple[float, float, float, float]]
) -> tuple[dict[str, Any], list[int]]:
    """Steps every row with its chosen intent and drains the batch events.

    A row whose intent the kernel refuses as invalid (an entry while a position is open) takes a
    hold in this step instead; the row is left unchanged by the refusal.

    Args:
        batch: The ``BatchTradingEnvironment`` binding.
        chosen: One action row ``[intent, lots, stop_ticks, target_ticks]`` per environment.

    Returns:
        The columnar step output with refused rows replaced by their holds, and the list of
        rows whose intent was refused.

    Raises:
        RuntimeError: If a row failed, or was refused for a reason other than an invalid intent.
    """
    count = len(chosen)
    flat = [value for action_row in chosen for value in action_row]
    columns = batch.step(flat, [True] * count)
    _require_rows(columns["status"], "step", columns["reason"])
    refused = [
        row
        for row, (status, reason) in enumerate(
            zip(columns["status"], columns["reason"], strict=True)
        )
        if int(status) == STATUS_REFUSED and int(reason) == REASON_INVALID_ACTION
    ]
    if refused:
        held: list[float] = []
        for row, action_row in enumerate(chosen):
            held.extend(HOLD_ROW if row in refused else action_row)
        replay = batch.step(held, [row in refused for row in range(count)])
        _require_rows([replay["status"][row] for row in refused], "step")
        for key in _ROW_COLUMNS:
            for row in refused:
                columns[key][row] = replay[key][row]
    batch.drain_events()
    return columns, refused


def _native() -> ModuleType:
    """Imports the native extension module.

    Returns:
        The ``qrl_native`` module.
    """
    return importlib.import_module("qrl_native")


def observation_dimension(spec: Mapping[str, Any]) -> int:
    """Length of the flattened observation for an environment spec dict.

    Args:
        spec: Environment specification with ``obs_window``, ``feature_width`` and optionally
            ``feature_validity_channels``.

    Returns:
        Number of floats in one flattened observation.
    """
    window = int(spec["obs_window"])
    width = int(spec["feature_width"])
    observed = width * (2 if spec.get("feature_validity_channels", False) else 1)
    account = ACCOUNT_V2_WIDTH if spec.get("account_v2") else ACCOUNT_WIDTH
    if spec.get("entry_state_visibility"):
        account += 4
    return window * observed + window + account


def encode_intent(intent: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Encodes one intent as the batch action row ``[intent, lots, stop_ticks, target_ticks]``.

    Args:
        intent: A hold intent or an entry intent with side, lots and tick levels.

    Returns:
        The four-value action row; hold is all zeros.

    Raises:
        ValueError: If the intent kind or side is unknown.
    """
    kind = intent.get("kind")
    if kind == "hold":
        return HOLD_ROW
    if kind != "enter":
        raise ValueError(f"unknown intent kind {kind!r}")
    side = intent.get("side")
    if side not in _SIDE_CODES:
        raise ValueError(f"unknown side {side!r}")
    return (
        _SIDE_CODES[str(side)],
        float(intent["lots"]),
        float(intent["stop_ticks"]),
        float(intent["target_ticks"]),
    )


def _validated_table(action_table: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copies the action table after checking every intent.

    Args:
        action_table: Explicit intents indexed by the action.

    Returns:
        Copies of the intents in table order.

    Raises:
        ValueError: If the table is empty or holds an invalid intent.
    """
    if not action_table:
        raise ValueError("the action table must hold at least one intent")
    table = [dict(intent) for intent in action_table]
    for intent in table:
        encode_intent(intent)
    return table


def flatten_observation(observation: Mapping[str, Any]) -> NDArray[np.float32]:
    """Flattens one observation dict of the binding into the adapter's vector.

    Args:
        observation: Dict with ``seq``, ``seq_mask`` and ``account`` entries.

    Returns:
        One-dimensional float32 vector: window, mask, then account coordinates.
    """
    return np.concatenate(
        (
            np.asarray(observation["seq"], dtype=np.float32),
            np.asarray(observation["seq_mask"], dtype=np.float32),
            np.asarray(observation["account"], dtype=np.float32),
        )
    )


def _columns_to_observations(columns: Mapping[str, Any]) -> NDArray[np.float32]:
    """Flattens the columnar batch observations into one row per environment.

    Args:
        columns: Columnar batch output with ``seq``, ``seq_mask`` and ``account`` lists.

    Returns:
        Float32 matrix with one flattened observation per row.
    """
    return np.concatenate(
        (
            np.asarray(columns["seq"], dtype=np.float32),
            np.asarray(columns["seq_mask"], dtype=np.float32),
            np.asarray(columns["account"], dtype=np.float32),
        ),
        axis=1,
    )


class NativeTradingEnv(Env[NDArray[np.float32], int]):
    """One native environment episode-by-episode as a Gymnasium environment."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        *,
        spec: Mapping[str, Any],
        bars: Sequence[Mapping[str, Any]],
        features: Sequence[Sequence[float | None]],
        action_table: Sequence[Mapping[str, Any]],
        session_ids: Sequence[int] | None = None,
        diagnostics: str = "standard",
    ) -> None:
        """Builds the native environment and the Gymnasium spaces.

        Args:
            spec: Environment specification dict of the binding.
            bars: Bar dicts of the binding, in strictly increasing time order.
            features: Feature rows; ``None`` marks a missing value.
            action_table: Explicit intents; action ``i`` is the ``i``-th intent.
            session_ids: Optional session identifier per bar.
            diagnostics: Diagnostics level, ``full``, ``standard`` or ``benchmark``.
        """
        self._actions = _validated_table(action_table)
        self._env = _native().TradingEnvironment(
            dict(spec),
            list(bars),
            [list(row) for row in features],
            None if session_ids is None else list(session_ids),
            diagnostics,
        )
        dimension = observation_dimension(spec)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dimension,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self._actions))

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Starts a new episode at the first bar.

        Args:
            seed: Episode seed; when omitted a seed is drawn from the environment generator.
            options: Unused Gymnasium options.

        Returns:
            The first observation and an info dict holding the episode seed.
        """
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        observation = self._env.reset(episode_seed)
        return flatten_observation(observation), {"episode_seed": episode_seed}

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Applies the intent at ``action`` on the current bar.

        Args:
            action: Index into the action table.

        Returns:
            Observation, reward, terminated, truncated and an info dict.

        Raises:
            ValueError: If ``action`` is outside the table or the kernel refuses a non-intent error.
        """
        if not self.action_space.contains(int(action)):
            raise ValueError(f"action {action!r} is outside the action table")
        refused = False
        try:
            transition = self._env.step(self._actions[int(action)])
        except ValueError as error:
            if "invalid action" not in str(error):
                raise
            refused = True
            transition = self._env.step({"kind": "hold"})
        terminated = bool(transition["terminated"])
        truncated = bool(transition["truncated"]) and not terminated
        info: dict[str, Any] = {
            "equity_cents": transition["equity_cents"] / MONEY_UNITS_PER_CENT,
            "decision_index": int(transition["decision_index"]),
            "breach": transition["breach"],
            "reward_parts": dict(transition["reward_parts"]),
            "action_refused": refused,
        }
        return (
            flatten_observation(transition["observation"]),
            float(transition["reward"]),
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        """Ends the native episode; further calls other than reset are refused by the kernel."""
        self._env.close()


class NativeGymVectorEnv(GymVectorEnv[NDArray[np.float32], NDArray[np.int64], Any]):
    """``count`` native environments over one shared dataset as a Gymnasium ``VectorEnv``.

    Uses same-step autoreset: a row that terminates or truncates returns its terminal observation
    in ``infos["final_obs"]`` and is reset with a deterministic seed in the same step.
    """

    def __init__(
        self,
        *,
        spec: Mapping[str, Any],
        bars: Sequence[Mapping[str, Any]],
        features: Sequence[Sequence[float | None]],
        action_table: Sequence[Mapping[str, Any]],
        count: int,
        threads: int = 1,
        session_ids: Sequence[int] | None = None,
        diagnostics: str = "standard",
        base_seed: int = 0,
    ) -> None:
        """Builds the native batch and the Gymnasium spaces.

        Args:
            spec: Environment specification dict of the binding.
            bars: Bar dicts of the binding, shared by every row.
            features: Feature rows shared by every row; ``None`` marks a missing value.
            action_table: Explicit intents; action ``i`` is the ``i``-th intent.
            count: Number of environments (rows) in the batch.
            threads: Worker threads of the batch pool.
            session_ids: Optional session identifier per bar.
            diagnostics: Diagnostics level of every row.
            base_seed: Base of the deterministic per-row episode seeds.
        """
        actions = _validated_table(action_table)
        self._action_rows = [encode_intent(intent) for intent in actions]
        self._batch = _native().BatchTradingEnvironment(
            dict(spec),
            list(bars),
            [list(row) for row in features],
            count,
            threads,
            None if session_ids is None else list(session_ids),
            diagnostics,
        )
        self.num_envs = int(count)
        self.render_mode = None
        self.autoreset_mode = AutoresetMode.SAME_STEP
        self.metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}
        self.single_observation_space = spaces.Box(
            -np.inf, np.inf, shape=(observation_dimension(spec),), dtype=np.float32
        )
        self.single_action_space = spaces.Discrete(len(actions))
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self._base_seed = int(base_seed)
        self._episodes = [0] * self.num_envs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Starts a new episode in every row; the episode counts restart.

        Args:
            seed: New base seed of the batch; when omitted the previous base seed is kept.
            options: Unused Gymnasium options.

        Returns:
            One flattened observation per row and an empty info dict.
        """
        if seed is not None:
            self._base_seed = int(seed)
        self._episodes = [0] * self.num_envs
        rows = list(range(self.num_envs))
        columns = self._batch.reset(rows, [_row_seed(self._base_seed, row, 0) for row in rows])
        _require_rows(columns["status"], "reset")
        return _columns_to_observations(columns), {}

    def step(
        self, actions: NDArray[np.int64]
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.bool_],
        dict[str, Any],
    ]:
        """Applies one action index per row and auto-resets the rows that finished.

        Args:
            actions: Action index per row.

        Returns:
            Observations, rewards, terminations, truncations and the batched info dict.

        Raises:
            ValueError: If an action is outside the table.
            RuntimeError: If a row failed or was refused for a reason other than an invalid intent.
        """
        indices = np.asarray(actions, dtype=np.int64).reshape(-1)
        if indices.shape[0] != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {indices.shape[0]}")
        if np.any(indices < 0) or np.any(indices >= len(self._action_rows)):
            raise ValueError("an action is outside the action table")
        chosen = [self._action_rows[int(action)] for action in indices]
        columns, refused = _step_rows(self._batch, chosen)
        observations = _columns_to_observations(columns)
        rewards = np.asarray(columns["reward"], dtype=np.float64)
        terminations = np.asarray(columns["terminated"], dtype=bool)
        truncations = np.asarray(columns["truncated"], dtype=bool) & ~terminations
        infos: dict[str, Any] = {}
        done_rows: list[int] = []
        for row in range(self.num_envs):
            info: dict[str, Any] = {
                "equity_cents": columns["equity_cents"][row] / MONEY_UNITS_PER_CENT,
                "breach": columns["breach"][row],
                "action_refused": row in refused,
            }
            if terminations[row] or truncations[row]:
                infos = self._add_info(
                    infos,
                    {"final_obs": observations[row].copy(), "final_info": dict(info)},
                    row,
                )
                done_rows.append(row)
            infos = self._add_info(infos, info, row)
        if done_rows:
            for row in done_rows:
                self._episodes[row] += 1
            reset = self._batch.reset(
                done_rows,
                [_row_seed(self._base_seed, row, self._episodes[row]) for row in done_rows],
            )
            _require_rows(reset["status"], "auto-reset")
            observations[done_rows] = _columns_to_observations(reset)
        return observations, rewards, terminations, truncations, infos

    def close(self, **kwargs: Any) -> None:
        """Closes every native environment of the batch.

        Args:
            **kwargs: Unused Gymnasium close options.
        """
        self._batch.close()


class NativeVecEnv(VecEnv):
    """``count`` native environments over one shared dataset as an SB3 ``VecEnv``."""

    def __init__(
        self,
        *,
        spec: Mapping[str, Any],
        bars: Sequence[Mapping[str, Any]],
        features: Sequence[Sequence[float | None]],
        action_table: Sequence[Mapping[str, Any]],
        count: int,
        threads: int = 1,
        session_ids: Sequence[int] | None = None,
        diagnostics: str = "standard",
        base_seed: int = 0,
    ) -> None:
        """Builds the native batch and the SB3 spaces.

        Args:
            spec: Environment specification dict of the binding.
            bars: Bar dicts of the binding, shared by every row.
            features: Feature rows shared by every row; ``None`` marks a missing value.
            action_table: Explicit intents; action ``i`` is the ``i``-th intent.
            count: Number of environments (rows) in the batch.
            threads: Worker threads of the batch pool.
            session_ids: Optional session identifier per bar.
            diagnostics: Diagnostics level of every row.
            base_seed: Base of the deterministic per-row episode seeds.
        """
        actions = _validated_table(action_table)
        self._action_rows = [encode_intent(intent) for intent in actions]
        self._batch = _native().BatchTradingEnvironment(
            dict(spec),
            list(bars),
            [list(row) for row in features],
            count,
            threads,
            None if session_ids is None else list(session_ids),
            diagnostics,
        )
        dimension = observation_dimension(spec)
        super().__init__(
            count,
            spaces.Box(-np.inf, np.inf, shape=(dimension,), dtype=np.float32),
            spaces.Discrete(len(actions)),
        )
        self._base_seed = int(base_seed)
        self._episodes = [0] * count
        self._pending: NDArray[Any] | None = None

    def _seed_of(self, row: int) -> int:
        """Deterministic episode seed of a row for its current episode.

        Args:
            row: Row index.

        Returns:
            Seed derived from the base seed, the row and its episode count.
        """
        return _row_seed(self._base_seed, row, self._episodes[row])

    def reset(self) -> NDArray[np.float32]:
        """Starts a new episode in every row.

        Returns:
            One flattened observation per row.
        """
        rows = list(range(self.num_envs))
        columns = self._batch.reset(rows, [self._seed_of(row) for row in rows])
        _require_rows(columns["status"], "reset")
        return _columns_to_observations(columns)

    def step_async(self, actions: NDArray[Any]) -> None:
        """Stores one action index per row for the next :meth:`step_wait`.

        Args:
            actions: Action index per row.
        """
        self._pending = np.asarray(actions)

    def step_wait(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.bool_], list[dict[str, Any]]]:
        """Applies the pending actions, refused entries as holds, and auto-resets finished rows.

        Returns:
            Observations, rewards, done flags and one info dict per row.

        Raises:
            RuntimeError: If called without a pending action, or a row failed or was refused for a
                reason other than an invalid intent.
        """
        if self._pending is None:
            raise RuntimeError("step_wait called before step_async")
        chosen = [self._action_rows[int(action)] for action in self._pending]
        columns, refused = _step_rows(self._batch, chosen)
        observations = _columns_to_observations(columns)
        rewards = np.asarray(columns["reward"], dtype=np.float64)
        terminated = np.asarray(columns["terminated"], dtype=bool)
        truncated = np.asarray(columns["truncated"], dtype=bool) & ~terminated
        finished = terminated | truncated
        infos: list[dict[str, Any]] = []
        for row in range(self.num_envs):
            info: dict[str, Any] = {
                "equity_cents": columns["equity_cents"][row] / MONEY_UNITS_PER_CENT,
                "breach": columns["breach"][row],
                "action_refused": row in refused,
            }
            if finished[row]:
                info["terminal_observation"] = observations[row].copy()
                info["TimeLimit.truncated"] = bool(truncated[row])
            infos.append(info)
        done_rows = [row for row in range(self.num_envs) if finished[row]]
        if done_rows:
            for row in done_rows:
                self._episodes[row] += 1
            reset = self._batch.reset(done_rows, [self._seed_of(row) for row in done_rows])
            _require_rows(reset["status"], "auto-reset")
            observations[done_rows] = _columns_to_observations(reset)
        self._pending = None
        return observations, rewards, finished, infos

    def close(self) -> None:
        """Closes every native environment of the batch."""
        self._batch.close()

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        """Returns a per-row attribute; only ``render_mode`` exists and is ``None``.

        Args:
            attr_name: Attribute name.
            indices: Unused row selection.

        Returns:
            One value per row.

        Raises:
            NotImplementedError: For any other attribute.
        """
        if attr_name == "render_mode":
            return [None] * self.num_envs
        raise NotImplementedError("native rows expose no per-row Python attributes")

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        """Rejects attribute assignment on native rows.

        Args:
            attr_name: Attribute name.
            value: Value that would be assigned.
            indices: Unused row selection.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("native rows expose no per-row Python attributes")

    def env_method(
        self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any
    ) -> list[Any]:
        """Rejects method calls on native rows.

        Args:
            method_name: Method name.
            *method_args: Positional arguments.
            indices: Unused row selection.
            **method_kwargs: Keyword arguments.

        Returns:
            Never returns normally.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("native rows expose no per-row Python methods")

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        """Reports that no row is wrapped.

        Args:
            wrapper_class: Wrapper class being queried.
            indices: Unused row selection.

        Returns:
            False for every row.
        """
        return [False] * self.num_envs

    @staticmethod
    def _require(
        statuses: Sequence[int], operation: str, reasons: Sequence[int] | None = None
    ) -> None:
        """Raises for a failed row, and for a refused row unless its reason is an invalid intent.

        Args:
            statuses: Status code per row.
            operation: Name of the operation for the error message.
            reasons: Reason code per row. When given, invalid-intent refusals pass because the
                caller replaces them with holds.

        Raises:
            RuntimeError: If a row failed or was refused for another reason.
        """
        _require_rows(statuses, operation, reasons)


__all__ = [
    "NativeGymVectorEnv",
    "NativeTradingEnv",
    "NativeVecEnv",
    "encode_intent",
    "flatten_observation",
    "observation_dimension",
]
