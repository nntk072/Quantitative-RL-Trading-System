"""Step-level parity of the native kernel with production ``TradingEnv`` on the breach, completion and non-episodic paths.

The guardrails are tightened so the maximum-loss and trailing limits breach on some seeds. In an episodic run a breach
terminates the episode with the reward's breach outcome: ``survival`` scores -1 and ``pnl`` the breach penalty. In a
non-episodic run (the year's split) a breach latches the year or the session and the episode walks on: production's reward
then carries no breach flag (``done and not truncated``), so the ordinary reward is paid. The seeds that never breach run to
the last bar and complete. Each step's equity, reward and termination flags are compared with production on the trade-setup
path (D-101), with the entry-decoding refusal set aside for the measurement.

Non-vacuity: for each case, across the seeds, the probe must cover what its case is about: an episodic case must breach and
complete, and a non-episodic case must latch a breach while the episode continues to the last bar.
"""

from __future__ import annotations

import numpy as np
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import BARS, COST, _bars
from tests.unit.native_environment.test_step_parity_production_stop_modes import (
    EOD_RISK,
    _explicit_actions,
    _features,
    _ReferenceStrategy,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
# (reward mode, episodic): the survival reward is terminal on breach whatever the scope.
CASES = [("survival", True), ("pnl", True), ("survival", False), ("pnl", False)]
# Tight loss limits (fractions of the initial balance) so that the seeds breach while the account still trades.
GUARD = {"max_loss_limit_initial_pct": 0.004, "trailing_dd_limit": 0.004}


def _env(native: bool, bars, features, mode: str, episodic: bool) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        initial_balance=100_000.0,
        episodic=episodic,
        use_sweep_reward=False,
        cost_model=COST,
        tick_execution_required=False,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        native_environment=native,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        allow_agent_sl_mode=True,
        strategy=_ReferenceStrategy(),
        eod_risk=EOD_RISK,
        reward_mode=mode,
        guardrail_kwargs=GUARD,
    )


def _run(monkeypatch: pytest.MonkeyPatch, seed: int, mode: str, episodic: bool) -> tuple[str, bool]:
    """Per-step parity for one seed. Returns how the episode ended (``breach`` or ``complete``) and whether production
    latched a breach on the way (its ``breach_reason``).
    """
    bars = _bars(seed)
    features = _features(bars)
    reference = _env(False, bars, features, mode, episodic)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, mode, episodic)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    ending = "complete"
    latched = False
    label = f"{mode} episodic={episodic} seed {seed}"
    for step, action in enumerate(_explicit_actions(seed)):
        _, reward_py, done_py, trunc_py, info_py = reference.step(action)
        _, reward_native, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"{label} step {step}"
        )
        np.testing.assert_allclose(
            float(reward_native),
            float(reward_py),
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"{label} step {step} reward",
        )
        assert (bool(done_native), bool(trunc_native)) == (bool(done_py), bool(trunc_py)), (
            f"{label} step {step}: termination flags"
        )
        # Production latches the breach on its state: the session is blocked, or the year failed (rollout scope).
        latched = latched or bool(reference.breached_sessions) or bool(reference._year_failed)
        if done_py:
            ending = "breach"
        if done_py or trunc_py or done_native or trunc_native:
            break
    return ending, latched


@pytest.mark.parametrize(
    ("mode", "episodic"),
    CASES,
    ids=[f"{m}-{'episodic' if e else 'non_episodic'}" for m, e in CASES],
)
@pytest.mark.parametrize("seed", SEEDS)
def test_breach_completion_and_scope_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int, mode: str, episodic: bool
) -> None:
    _run(monkeypatch, seed, mode, episodic)


@pytest.mark.parametrize(
    ("mode", "episodic"),
    CASES,
    ids=[f"{m}-{'episodic' if e else 'non_episodic'}" for m, e in CASES],
)
def test_breach_and_completion_paths_are_exercised(
    monkeypatch: pytest.MonkeyPatch, mode: str, episodic: bool
) -> None:
    """Episodic cases breach and complete; non-episodic cases latch a breach and the episode runs on to the last bar."""
    results = [_run(monkeypatch, seed, mode, episodic) for seed in SEEDS]
    endings = [ending for ending, _ in results]
    if episodic:
        assert "breach" in endings, f"{mode}: no seed breached; the probe exercised no breach"
        assert "complete" in endings, (
            f"{mode}: no seed completed; the probe exercised no completion"
        )
    else:
        assert any(latched for _, latched in results), f"{mode}: no seed latched a breach"
        assert "complete" in endings, f"{mode}: no non-episodic run reached the last bar"
