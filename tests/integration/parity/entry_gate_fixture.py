"""Generator of the entry-gate fixture (NATIVE-ENVIRONMENT, scalar entry gates).

Runs the real ``ActionIntentRuntimeMixin._prepare_action_intent`` over seeded random cases. The
strategy-specific predicates are supplied by the stub (the NY session boundary, the open blackout,
the manipulation lock, and the strategy's ``validate_entry`` and its reason), and the stub records
each one so the Rust gate gets exactly the inputs the Python run used. The entry state machine, the
rejection counters, the cap and the cooldown are the real code. The Rust port
(``native/environment/src/entry_gate.rs``) must reproduce each case's outcome.

Regenerate with ``QRL_REGENERATE_ENTRY_GATE_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simulation.entry_state import EntryCandidate, EntryStateMachine
from simulation.environment.diagnostics.runtime import DiagnosticsRuntimeMixin
from simulation.environment.entries.action_intent import ActionIntentRuntimeMixin
from simulation.environment.entry_diagnostics import _empty_entry_diag

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "entry_gate_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_ENTRY_GATE_FIXTURE"
SEED = 20261204
CASE_COUNT = 2000

# A small fixed bar layout: ten bars, the NY session bars skip bars 3, 6, and 9 (a gap), and the
# session id changes from bar 5 on.
N_BARS = 10
NY_INDICES = [0, 1, 2, 4, 5, 7, 8, 9]
SESSION_IDS = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
MACHINE_STATES = (None, "FLAT", "CANDIDATE", "ARMED", "IN_POSITION")
REFUSAL_REASONS = ("entry_gate", "premium_block", "discount_block")


class _Strategy:
    """Strategy stub: the only predicates the gate reads, with their results recorded."""

    name = "entry_gate_stub"
    previous_session_pd_gate = False

    def __init__(self, gate_ok: bool, reason: str) -> None:
        self.gate_ok = gate_ok
        self.reason = reason
        self.validate_calls = 0

    def validate_entry(self, *, direction: int, row: Any) -> bool:
        self.validate_calls += 1
        return self.gate_ok

    def entry_rejection_reason(self, *, direction: int, row: Any) -> str:
        return self.reason


class _Gate(ActionIntentRuntimeMixin, DiagnosticsRuntimeMixin):
    """The real mixins with the strategy-specific predicates stubbed."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.strategy_actions = case["strategy_actions"]
        self.trade_setup_actions = case["trade_setup_actions"]
        self.block_overnight = case["block_overnight"]
        self.entry_intensity_threshold = 0.5
        self._decision_action = {"intensity_u": case["intensity"]}
        self._decoded = (case["decoded_direction"], case["risk_frac"], 1.0, "fixed")
        self._boundary = case["boundary"]
        self._blackout = case["open_blackout"]
        self._lock_flag = case["manipulation_locked"]
        self.strategy = _Strategy(case["strategy_gate_ok"], case["strategy_reason"])
        self.max_entries_per_session = case["max_entries"]
        self._session_entry_counts = {case["session_id"]: case["session_count"]}
        self.entry_cooldown_bars = case["cooldown_bars"]
        self._cooldown_until_bar = case["cooldown_until"]
        self.step_idx = case["step_idx"]
        self.entry_not_before_index = 0
        self.entry_rules_active = bool(case["strategy_actions"])
        self._ny_indices = np.asarray(NY_INDICES, dtype=np.int64)
        self._session_ids_arr = (
            np.asarray(SESSION_IDS, dtype=np.int64) if case["session_ids_present"] else None
        )
        self._n_bars = N_BARS
        self._entry_diag = _empty_entry_diag(entry_state_machine=True)
        self._trigger_requested_this_step = False
        self._current_decision_id = 0
        self._entry_rejection_reason: str = ""
        self._entry_rejection_decision_id: int | None = None
        self.rejects: list[str] = []
        self.entry_state_machine: EntryStateMachine | None = None
        if case["machine"] is not None:
            machine = EntryStateMachine(candidate_max_age_bars=12)
            machine.state = case["machine"]
            if case["machine"] == "ARMED":
                machine.candidate = EntryCandidate(
                    direction=case["trigger_direction"],
                    setup_types=("entry_gate_stub",),
                    origin_bar=0,
                    setup_levels_snapshot=(),
                )
            self.entry_state_machine = machine

    def _session_cap(self, _session_id: int) -> int:
        return int(self.max_entries_per_session)

    def _decode_action(self, action: Any, feat_row: Any) -> tuple[int, float, float, str]:
        return self._decoded

    def _note_session_open(self, session_id: int, feat_row: Any) -> None:
        return None

    def _arm_po3_confirm(self, session_id: int) -> None:
        return None

    def _is_ny_session_boundary(self) -> bool:
        return bool(self._boundary)

    def _in_open_blackout(self, session_id: int) -> bool:
        return bool(self._blackout)

    def _lock_unconfirmed_side(
        self,
        discrete_action: int,
        feat_row: Any,
        risk_frac: float,
        *,
        entry_candidate: EntryCandidate | None = None,
    ) -> tuple[int, float]:
        # The lock is the caller input of the Rust gate: it refuses a non-zero side when set.
        if not self.strategy_actions or discrete_action == 0:
            return discrete_action, risk_frac
        if self._lock_flag:
            self._reject("manipulation_unconfirmed")
            return 0, 0.0
        return discrete_action, risk_frac

    def _reject(self, reason: str) -> None:
        self.rejects.append(reason)
        super()._reject(reason)


def _run_case(case: dict[str, Any]) -> dict[str, Any]:
    gate = _Gate(case)
    action_requested = bool(gate._entry_action_requested(case["decoded_direction"]))
    machine_before = gate.entry_state_machine.trigger_refused if gate.entry_state_machine else 0
    pending_order = {"order_type": "market"} if case["pending"] else None
    result = gate._prepare_action_intent(
        0,
        pd.Series(dtype=object),
        None,
        case["session_id"],
        case["fill_idx"],
        pending_order,
    )
    entry_machine = result[0]
    discrete_action, risk_frac = result[2], result[3]
    candidate = result[6]
    trigger_refused = (
        entry_machine.trigger_refused - machine_before if entry_machine is not None else 0
    )
    strategy = gate.strategy
    refusal = strategy.reason if strategy.validate_calls > 0 and not strategy.gate_ok else None
    return {
        "input": {
            **case,
            "action_requested": action_requested,
            "strategy_refusal": refusal,
        },
        "expected": {
            "direction": int(discrete_action),
            "risk_frac": float(risk_frac),
            "candidate": None if candidate is None else int(candidate.direction),
            "trigger_requested": bool(gate._trigger_requested_this_step),
            "rejects": gate.rejects,
            "trigger_refused": int(trigger_refused),
        },
    }


def _sample_case(rng: random.Random) -> dict[str, Any]:
    strategy_actions = rng.random() < 0.6
    trade_setup = rng.random() < 0.2
    machine = rng.choices(MACHINE_STATES, weights=(2, 1, 1, 4, 2))[0]
    session_id = rng.choice((1, 2))
    fill_idx = rng.choice((1, 2, 4, 5, 6, 8, 10))
    cooldown_bars = rng.choice((0, 2))
    max_entries = rng.choice((0, 1, 2))
    return {
        "strategy_actions": strategy_actions,
        "trade_setup_actions": trade_setup,
        "block_overnight": rng.random() < 0.7,
        "machine": machine,
        "trigger_direction": rng.choice((1, -1)),
        "decoded_direction": rng.choices((1, -1, 0), weights=(4, 4, 1))[0],
        "risk_frac": rng.choice((0.0, 0.01, 0.02)),
        "intensity": rng.choices((0.2, 0.9), weights=(1, 3))[0],
        "pending": rng.random() < 0.15,
        "boundary": rng.random() < 0.3,
        "open_blackout": rng.random() < 0.15,
        "manipulation_locked": rng.random() < 0.3,
        "strategy_gate_ok": rng.random() < 0.7,
        "strategy_reason": rng.choice(REFUSAL_REASONS),
        "session_id": session_id,
        "session_count": rng.choice((0, 1, 2)),
        "max_entries": max_entries,
        "cooldown_bars": cooldown_bars,
        "cooldown_until": rng.choice((4, 7)),
        "step_idx": 5,
        "fill_idx": fill_idx,
        "session_ids_present": rng.random() < 0.5,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(SEED)
    cases = [_run_case(_sample_case(rng)) for _ in range(CASE_COUNT)]
    return {
        "schema": "entry_gate_v1",
        "seed": SEED,
        "n_bars": N_BARS,
        "ny_indices": NY_INDICES,
        "session_ids": SESSION_IDS,
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
