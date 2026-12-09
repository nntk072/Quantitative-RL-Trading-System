"""Step-level parity of the native kernel with production ``TradingEnv`` under the repeated-payout policy.

A flat account whose balance reaches the profit target withdraws the amount above the operating balance (scaled to one
half under a dynamic drawdown) and resets its anchors (``trading/policy/repeated_payout.py``,
``episode/lifecycle.py::_handle_repeated_payout``). An episodic run ends on the payout (``done = True``); a non-episodic
run continues and counts the cycle. Each step's equity (after the withdrawal), reward and termination flags are compared
with production on the trade-setup path (D-101), with the entry-decoding refusal set aside for the measurement.

Non-vacuity: for the paying variants, across the seeds the probe must pay at least one payout in each scope, and in the
episodic scope at least one run must end on the payout while in the non-episodic scope one run must pay and continue to
the last bar. The no-daily-limit variant must refuse at least one entry for zero capacity.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest

import simulation.environment.native_facade as facade
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import (
    BARS,
    COST,
    _bars,
    _equity_mismatches,
    _SwingStrategy,
    _trade_setup_features,
)
from tests.unit.native_environment.test_step_parity_production_stop_modes import (
    EOD_RISK,
    _explicit_actions,
    _features,
    _ReferenceStrategy,
)
from tests.unit.native_environment.test_step_parity_production_tick_mode import (
    _actions as _tick_actions,
)
from tests.unit.native_environment.test_step_parity_production_tick_mode import (
    _tape as _tick_tape,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
OPERATING_BALANCE = 100_000.0
# A small target so that the seeds reach it while the account still trades.
PROFIT_TARGET = 100_050.0
POLICY = {
    "mode": "repeated_payout",
    "operating_balance": OPERATING_BALANCE,
    "profit_target_balance": PROFIT_TARGET,
    "max_loss_limit_initial_pct": 0.05,
}


# Sizing and daily-limit variants of the policy: the default dynamic sizing, the fixed mode (which repeated payout sizes as
# dynamic), and a disabled daily-loss limit (zero capacity limit in the budget).
VARIANTS: dict[str, dict[str, Any]] = {
    "dynamic": {},
    "fixed_mode": {"risk_mode": "fixed", "fixed_risk_usd": 500.0},
    "no_daily_limit": {"policy": {"daily_loss_limit_pct": 0.0}},
}
# The variants whose production run pays payouts on these bars. ``no_daily_limit`` does not (its capacity is zero at the
# session anchor, so it trades only above it), and is checked for the capacity refusal instead.
PAYING_VARIANTS = ["dynamic", "fixed_mode"]


def _env(native: bool, bars, features, episodic: bool, variant: str = "dynamic") -> TradingEnv:
    options = VARIANTS[variant]
    policy = {**POLICY, **options.get("policy", {})}
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        initial_balance=OPERATING_BALANCE,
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
        reward_mode="pnl",
        trading_policy=policy,
        **{key: value for key, value in options.items() if key != "policy"},
    )


def _run(
    monkeypatch: pytest.MonkeyPatch, seed: int, episodic: bool, variant: str
) -> tuple[str, int, Counter[str]]:
    """Per-step parity for one seed. Returns how the episode ended (``payout``, ``breach``, ``complete``), how many
    payouts production paid, and production's reject reasons over the episode.
    """
    bars = _bars(seed)
    features = _features(bars)
    reference = _env(False, bars, features, episodic, variant)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, episodic, variant)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    ending = "complete"
    label = f"{variant} episodic={episodic} seed {seed}"
    for step, action in enumerate(_explicit_actions(seed)):
        payouts_before = len(reference.payout_events)
        _, reward_py, done_py, trunc_py, info_py = reference.step(action)
        _, reward_native, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"{label} step {step} equity"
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
        paid_now = len(reference.payout_events) > payouts_before
        assert paid_now == (int(info_native["payout_cents"]) > 0), f"{label} step {step} payout"
        if paid_now:
            assert round(float(reference.payout_events[-1]["payout"]) * 100) == int(
                info_native["payout_cents"]
            ), f"{label} step {step} payout amount"
        if done_py and not trunc_py and paid_now:
            ending = "payout"
        elif done_py:
            ending = "breach"
        if done_py or trunc_py or done_native or trunc_native:
            break
    rejects = Counter(
        str(entry.get("entry_rejection_reason"))
        for entry in reference.trade_log
        if entry.get("type") == "reject"
    )
    return ending, len(reference.payout_events), rejects


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("episodic", [True, False], ids=["episodic", "non_episodic"])
@pytest.mark.parametrize("seed", SEEDS)
def test_payout_matches_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int, episodic: bool, variant: str
) -> None:
    _run(monkeypatch, seed, episodic, variant)


@pytest.mark.parametrize("variant", PAYING_VARIANTS)
@pytest.mark.parametrize("episodic", [True, False], ids=["episodic", "non_episodic"])
def test_payout_path_is_exercised(
    monkeypatch: pytest.MonkeyPatch, episodic: bool, variant: str
) -> None:
    """The probe is not vacuous: production pays payouts across the seeds. Episodic runs end on the payout; non-episodic
    runs pay and continue to the last bar.
    """
    results = [_run(monkeypatch, seed, episodic, variant) for seed in SEEDS]
    endings = [ending for ending, _, _ in results]
    payouts = sum(count for _, count, _ in results)
    assert payouts > 0, "production paid no payout; the probe exercised nothing"
    if episodic:
        assert "payout" in endings, "no episodic run ended on a payout"
    else:
        assert any(ending == "complete" and count > 0 for ending, count, _ in results), (
            "no non-episodic run paid and reached the last bar"
        )


def test_no_daily_limit_refuses_entries_at_zero_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the daily-loss limit disabled, the budget is the equity above the session anchor, so an entry at the anchor
    has no capacity. Production refuses it (``risk_capacity``) and the native kernel holds the bar, which the step parity
    above checks. This variant pays no payout on these bars, so its non-vacuity is the capacity refusal.
    """
    reasons: Counter[str] = Counter()
    for seed in SEEDS:
        reasons.update(_run(monkeypatch, seed, True, "no_daily_limit")[2])
    assert reasons["risk_capacity"] > 0, (
        f"production never refused an entry at zero capacity: {dict(reasons)}"
    )


def _limit_env(native: bool, bars, features) -> TradingEnv:
    """Trade-setup env on the two-quote tick tape with resting-limit entries, under repeated payout with no daily limit."""
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        tickbook=_tick_tape(bars),
        cost_model=COST,
        tick_execution_required=True,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        strategy=_SwingStrategy(),
        native_environment=native,
        trading_policy={**POLICY, "daily_loss_limit_pct": 0.0},
    )


def test_limit_entries_refused_at_zero_capacity_match_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resting limit is placed before its capacity is known. Production places it and refuses it at the fill for zero
    capacity (``risk_capacity``, ``order_type`` limit); the native kernel holds the bar without resting it. Equity is
    compared per step on the tick path. Non-vacuity: production refuses at least one limit order for zero capacity.
    """
    original = facade.refusals
    refused_limits = 0
    for seed in SEEDS:
        bars = _bars(seed)
        features = _trade_setup_features(bars)
        monkeypatch.setattr(
            facade,
            "refusals",
            lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
        )
        try:
            native = _limit_env(True, bars, features)
        finally:
            monkeypatch.setattr(facade, "refusals", original)
        reference = _limit_env(False, bars, features)
        reference.reset(seed=seed)
        native.reset(seed=seed)
        assert _equity_mismatches(reference, native, _tick_actions(seed)) == [], f"seed {seed}"
        refused_limits += sum(
            1
            for entry in reference.trade_log
            if entry.get("type") == "reject"
            and entry.get("entry_rejection_reason") == "risk_capacity"
            and entry.get("order_type") == "limit"
        )
    assert refused_limits > 0, "production never refused a limit order for zero capacity"
