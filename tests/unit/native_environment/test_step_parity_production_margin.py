"""Step-level equity parity of the native kernel with production ``TradingEnv`` under a margin requirement.

Production refuses an entry from flat when the equity is below its margin (``broker.open_position``: ``acc.equity < margin``,
margin ``price * lots * contract_size * margin_pct``); the refusal is ``insufficient_margin``. The native kernel refuses the
same fill (``Reason::InsufficientMargin``) from its fill-time margin factor (``margin_cents_per_tick_per_lot``). The probe runs
the trade-setup path (D-101) with the entry-decoding refusal set aside for the measurement, at the default balance and at a
small balance where the margin binds.

Non-vacuity: at the small balance production must refuse at least one entry for margin across the seeds, so the comparison
covers the refusal and not only fills.
"""

from __future__ import annotations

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
BALANCES = [2_000.0, 100_000.0]


def _env(native: bool, bars, features, balance: float) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        initial_balance=balance,
        episodic=True,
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
    )


def _run(monkeypatch: pytest.MonkeyPatch, seed: int, balance: float) -> int:
    """Equity parity per step for one seed; returns how many production entries the margin refused."""
    bars = _bars(seed)
    features = _features(bars)
    reference = _env(False, bars, features, balance)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, balance)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    refused: list[bool] = []
    open_position = reference.broker.open_position

    def _recording_open(*args, **kwargs):
        result = open_position(*args, **kwargs)
        refused.append(result is None)
        return result

    monkeypatch.setattr(reference.broker, "open_position", _recording_open)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    for step, action in enumerate(_explicit_actions(seed)):
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"balance {balance} seed {seed} step {step}"
        )
        if done_py or trunc_py or done_native or trunc_native:
            break
    return sum(refused)


@pytest.mark.parametrize("balance", BALANCES, ids=["small", "default"])
@pytest.mark.parametrize("seed", SEEDS)
def test_equity_matches_production_step_by_step_under_margin(
    monkeypatch: pytest.MonkeyPatch, seed: int, balance: float
) -> None:
    _run(monkeypatch, seed, balance)


def test_margin_refusal_is_exercised_at_the_small_balance(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe is not vacuous: production refuses entries for margin across the seeds at the small balance."""
    refusals = sum(_run(monkeypatch, seed, BALANCES[0]) for seed in SEEDS)
    assert refusals > 0, "production never refused an entry for margin; the probe exercised nothing"
