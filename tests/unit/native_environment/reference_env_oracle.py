"""Python reference for the native environment kernel (NATIVE-ENVIRONMENT, offline part).

The execution layer (fills, protective levels, forced exits, marks and the ledger) comes from
``tests/unit/native_execution/reference_oracle.py``. The environment layer uses the real Python
functions, not re-derived formulas:

- ``decisioning.observations.pad_observation_window`` for the sequence window and mask;
- ``decisioning.observations.normalized_account_vector`` for account-state-v1;
- ``simulation.environment.rewards.EquityLogGrowthReward`` and ``EquityDeltaReward``.

Window bounds follow ``TradingEnv._session_seq_start`` and ``_get_observation``: rows strictly
before the current bar, clipped to the current session when sessions are supplied. Balance follows
the domain identity ``equity = balance + unrealized`` with balance = initial + gross realized - fees.
The cases in ``env_differential_cases.py`` use bars only, so a decision fills at the next open.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from decisioning.observations import normalized_account_vector, pad_observation_window
from simulation.environment.rewards import EquityDeltaReward, EquityLogGrowthReward
from tests.unit.native_execution.reference_oracle import TICK_PRICE, ReferenceExecution

STARTING_CASH_CENTS_KEY = "starting_cash_cents"


class Refused(Exception):
    """An action the environment refuses without changing state."""


class BreachNotModelled(Exception):
    """Equity at or below zero; the native kernel refuses this path."""


def reference_window_start(current: int, window: int, sessions: list[int] | None) -> int:
    """First row of the sequence window of ``current`` (TradingEnv._session_seq_start)."""
    floor = max(0, current - window)
    if sessions is None:
        return floor
    session = sessions[current]
    index = current
    while index > floor and sessions[index - 1] == session:
        index -= 1
    return index


def reference_sequence_window(
    features: list[list[float]], sessions: list[int] | None, current: int, window: int, width: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Sequence window and mask of the decision at ``current``, via the real padder."""
    start = reference_window_start(current, window, sessions)
    rows = np.asarray(features[start:current], dtype=np.float64).reshape(current - start, width)
    seq, mask = pad_observation_window(rows, window)
    return np.asarray(seq, dtype=np.float64), np.asarray(mask, dtype=np.float64)


def _reward_for(spec: dict[str, Any]) -> Any:
    if spec["kind"] == "equity_log_growth":
        log_growth = EquityLogGrowthReward(scale=float(spec["scale"]))

        def log_reward(before_cents: int, after_cents: int) -> float:
            return float(
                log_growth(
                    0.0,
                    previous_equity=before_cents / 100.0,
                    equity=after_cents / 100.0,
                )
            )

        return log_reward
    if spec["kind"] == "equity_delta_r":
        delta = EquityDeltaReward(fixed_risk_usd=float(spec["fixed_risk_usd"]))

        def delta_reward(before_cents: int, after_cents: int) -> float:
            step_pnl = after_cents / 100.0 - before_cents / 100.0
            return float(delta(step_pnl))

        return delta_reward
    raise ValueError(f"unknown reward {spec['kind']!r}")


def _trailing_drawdown(peak: float, equity: float) -> float:
    """TradingEnv account trailing drawdown: (peak - equity) / peak, floored at zero."""
    if peak <= 0:
        return 0.0
    return max(0.0, (peak - equity) / peak)


class ReferenceEnvironment:
    """Oracle episode: one ``reset`` then ``step`` calls, each returning the transition record."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.case = case
        self.spec = case["spec"]
        self.execution = self.spec["execution"]
        self.bars: list[dict[str, Any]] = case["bars"]
        self.features: list[list[float]] = case["features"]
        self.sessions: list[int] | None = case.get("session_ids")
        self.width = int(self.spec["feature_width"])
        self.window = int(self.spec["obs_window"])
        self.initial_cents = int(self.execution[STARTING_CASH_CENTS_KEY])
        self.reward = _reward_for(self.spec["reward"])
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.oracle = ReferenceExecution(self.execution)
        self.current = 0
        self.finished = False
        self.peak = self.initial_cents
        self.equity = self.initial_cents
        self.fees = 0
        self.ledger_seen = 0
        self.pending_stop: int | None = None
        self.stop: int | None = None
        return self.observation()

    def balance_cents(self) -> int:
        return self.initial_cents + self.oracle.realized - self.fees

    def _absorb(self) -> None:
        for entry in self.oracle.ledger[self.ledger_seen :]:
            self.fees += int(entry["fee_cents"])
            if entry["kind"] == "mark":
                self.equity = int(entry["equity_cents"])
                self.peak = max(self.peak, self.equity)
        self.ledger_seen = len(self.oracle.ledger)

    def account(self, current: int) -> list[float]:
        lots = self.oracle.lots
        flat = lots == 0
        open_pnl_cents = 0 if flat else self.equity - self.balance_cents()
        distance = 0.0
        entry_ticks = self.oracle.entry_ticks
        if not flat and self.stop is not None and entry_ticks is not None:
            entry_price = entry_ticks * TICK_PRICE
            stop_price = self.stop * TICK_PRICE
            distance = entry_price - stop_price if lots > 0 else stop_price - entry_price
        values = normalized_account_vector(
            equity=self.equity / 100.0,
            initial_balance=self.initial_cents / 100.0,
            pos_dir=0.0 if flat else (1.0 if lots > 0 else -1.0),
            open_pnl=0.0 if flat else open_pnl_cents / 100.0,
            dist_to_sl=distance,
            trailing_dd=_trailing_drawdown(self.peak / 100.0, self.equity / 100.0),
            close=float(self.bars[current]["close"]) * TICK_PRICE,
        )
        return [float(value) for value in values]

    def observation(self) -> dict[str, Any]:
        seq, mask = reference_sequence_window(
            self.features, self.sessions, self.current, self.window, self.width
        )
        return {
            "decision_index": self.current,
            "seq": seq.reshape(-1).tolist(),
            "seq_mask": mask.reshape(-1).tolist(),
            "account": self.account(self.current),
        }

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        if self.finished:
            raise Refused("episode truncated at the last bar; reset first")
        if action["kind"] == "enter" and self.oracle.lots != 0:
            raise Refused("a position is already open")
        current = self.current
        nxt = current + 1
        before = self.equity
        if action["kind"] == "enter":
            decision_bar = self.bars[current]
            self.oracle.submit(
                {
                    "time_ns": decision_bar["time_ns"],
                    "seq": decision_bar["seq"] + 1,
                    "side": action["side"],
                    "lots": action["lots"],
                    "expires_at_ns": None,
                    "protection": {
                        "stop_ticks": action["stop_ticks"],
                        "targets": [{"ticks": action["target_ticks"], "lots": action["lots"]}],
                        "forced_exit_at_ns": None,
                    },
                }
            )
            self.pending_stop = action["stop_ticks"]
        self.oracle.process({"kind": "bar", **self.bars[nxt]})
        last = nxt + 1 == len(self.bars)
        if last:
            self.oracle.finish()
        self._absorb()
        stop = self.pending_stop
        self.pending_stop = None
        self.stop = None if self.oracle.lots == 0 else (stop if stop is not None else self.stop)
        self.current = nxt
        if self.equity <= 0:
            raise BreachNotModelled("equity at or below zero")
        self.finished = last
        return {
            "decision_index": nxt,
            "reward": self.reward(before, self.equity),
            "terminated": False,
            "truncated": last,
            "equity_cents": self.equity,
            "observation": self.observation(),
        }


def run_reference(case: dict[str, Any]) -> dict[str, Any]:
    """Replays a case. Each action yields a record: ``ok`` with the transition, or ``refused``."""
    env = ReferenceEnvironment(case)
    reset_observation = env.observation()
    records: list[dict[str, Any]] = []
    for index, action in enumerate(case["actions"]):
        try:
            records.append({"action_index": index, "status": "ok", **env.step(action)})
        except Refused as refusal:
            records.append({"action_index": index, "status": "refused", "reason": str(refusal)})
    return {
        "reset_observation": reset_observation,
        "records": records,
        "expected_ledger": env.oracle.ledger,
        "final_decision_index": env.current,
        "final_equity_cents": env.equity,
    }
