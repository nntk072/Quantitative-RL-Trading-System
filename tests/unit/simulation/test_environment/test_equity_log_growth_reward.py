from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from simulation.environment.env import TradingEnv
from simulation.environment.rewards import (
    DSRReward,
    EquityLogGrowthDrawdownReward,
    EquityLogGrowthReward,
)


def test_log_growth_sign_and_zero_change() -> None:
    reward = EquityLogGrowthReward(scale=100.0)
    assert reward(100.0, previous_equity=100_000.0, equity=100_100.0) > 0.0
    assert reward(-100.0, previous_equity=100_000.0, equity=99_900.0) < 0.0
    assert reward(0.0, previous_equity=100_000.0, equity=100_000.0) == pytest.approx(0.0)


def test_undiscounted_rewards_telescope_to_scaled_terminal_log_growth() -> None:
    equity = np.asarray([100_000.0, 100_125.0, 99_950.0, 100_400.0])
    reward = EquityLogGrowthReward(scale=100.0)
    rewards = [
        reward(0.0, previous_equity=float(before), equity=float(after))
        for before, after in zip(equity[:-1], equity[1:], strict=True)
    ]
    assert sum(rewards) == pytest.approx(100.0 * np.log(equity[-1] / equity[0]))


def test_reset_clears_reward_diagnostics() -> None:
    reward = EquityLogGrowthReward()
    reward(0.0, previous_equity=100_000.0, equity=100_100.0)
    assert reward.last_parts["equity_growth"] != 0.0
    reward.reset()
    assert reward.last_parts["equity_growth"] == 0.0


def test_dsr_reward_is_unchanged_by_equity_endpoint_kwargs() -> None:
    baseline = DSRReward(eta=0.01)
    with_extra_ledger_fields = DSRReward(eta=0.01)
    expected = baseline(125.0)
    actual = with_extra_ledger_fields(125.0, equity=100_125.0)
    assert actual == pytest.approx(expected)


def test_equity_endpoints_avoid_double_counting_step_pnl() -> None:
    reward = EquityLogGrowthReward(scale=100.0)
    net_equity = 100_080.0  # account equity after a $20 execution cost
    actual = reward(1_000.0, previous_equity=100_000.0, equity=net_equity)
    assert actual == pytest.approx(100.0 * np.log(net_equity / 100_000.0))
    assert reward.last_parts["equity_growth"] == pytest.approx(actual)


def test_hard_breach_uses_realized_equity_change_and_nonpositive_is_explicit() -> None:
    reward = EquityLogGrowthReward(scale=100.0, breach_penalty=-10.0)
    # A guardrail termination does not substitute an arbitrary reward for the
    # measured account loss; the hard limit remains enforced by the environment.
    assert reward(0.0, previous_equity=100_000.0, equity=90_000.0) == pytest.approx(
        100.0 * np.log(0.9)
    )
    assert reward(0.0, previous_equity=100_000.0, equity=0.0) == -10.0
    with pytest.raises(ValueError, match="positive previous_equity"):
        reward(0.0, previous_equity=0.0, equity=1.0)


@pytest.mark.parametrize(
    ("before", "after"),
    [(float("nan"), 100.0), (100.0, float("inf"))],
)
def test_nonfinite_equity_is_rejected(before: float, after: float) -> None:
    reward = EquityLogGrowthReward()
    with pytest.raises(ValueError, match="finite equity endpoints"):
        reward(0.0, previous_equity=before, equity=after)


@pytest.mark.parametrize(
    ("scale", "breach_penalty", "message"),
    [
        (0.0, -10.0, "scale must be finite and positive"),
        (True, -10.0, "scale must be finite and positive"),
        (100.0, 0.0, "breach_penalty must be finite and negative"),
    ],
)
def test_growth_reward_rejects_invalid_scaling_contract(
    scale: float, breach_penalty: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        EquityLogGrowthReward(scale=scale, breach_penalty=breach_penalty)


def test_growth_reward_requires_both_equity_endpoints() -> None:
    with pytest.raises(ValueError, match="requires previous_equity and equity"):
        EquityLogGrowthReward()(0.0, previous_equity=100_000.0)


def test_growth_reward_rejects_nonfinite_scaled_result() -> None:
    reward = EquityLogGrowthReward(scale=1e308)
    with pytest.raises(ValueError, match="produced a non-finite reward"):
        reward(0.0, previous_equity=1e-308, equity=1e308)


def test_growth_reward_is_selected_by_environment_and_uses_ledger_equity() -> None:
    count = 40
    index = pd.date_range("2025-01-06 08:00", periods=count, freq="1min")
    close = np.linspace(100.0, 101.0, count)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(count, 100.0),
            "session_id": np.zeros(count, dtype=int),
        },
        index=index,
    )
    features = pd.DataFrame({"close": close}, index=index)
    env = TradingEnv(
        bars,
        features,
        obs_window=10,
        reward_mode="equity_log_growth",
        equity_log_growth_scale=100.0,
    )
    assert isinstance(env.reward_fn, EquityLogGrowthReward)

    before = float(env.account.equity)
    env.account.close_trade(80.0)
    env.equity_curve.append(float(env.account.equity))
    result = env._calculate_reward(
        80.0,
        env._bar_at(0),
        env._feature_row_at(0),
        done=False,
        truncated=False,
    )
    assert result == pytest.approx(100.0 * np.log(env.account.equity / before))

    dsr_env = TradingEnv(bars, features, obs_window=10)
    dsr_env.account.close_trade(80.0)
    dsr_env.equity_curve.append(float(dsr_env.account.equity))
    dsr_reward = dsr_env._calculate_reward(
        80.0,
        dsr_env._bar_at(0),
        dsr_env._feature_row_at(0),
        done=False,
        truncated=False,
    )
    assert np.isfinite(dsr_reward)


def test_drawdown_growth_reward_charges_only_increases_and_hard_breach() -> None:
    reward = EquityLogGrowthDrawdownReward()
    reward.reset()

    first = reward(
        0.0,
        previous_equity=100.0,
        equity=101.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
    )
    second = reward(
        0.0,
        previous_equity=101.0,
        equity=100.0,
        peak_drawdown_pct=1.0,
        daily_drawdown_pct=1.0,
    )
    recovery = reward(
        0.0,
        previous_equity=100.0,
        equity=101.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
    )
    breached = reward(
        0.0,
        previous_equity=101.0,
        equity=100.0,
        peak_drawdown_pct=1.0,
        daily_drawdown_pct=1.0,
        hard_breach=True,
    )

    assert first == pytest.approx(100.0 * np.log(101.0 / 100.0))
    assert second == pytest.approx(100.0 * np.log(100.0 / 101.0) - 0.5 - 1.0)
    assert recovery == pytest.approx(100.0 * np.log(101.0 / 100.0))
    assert breached == pytest.approx(100.0 * np.log(100.0 / 101.0) - 0.5 - 1.0 - 10.0)


def test_drawdown_growth_reward_requires_positive_equity_or_hard_breach() -> None:
    reward = EquityLogGrowthDrawdownReward()

    with pytest.raises(ValueError, match="nonpositive equity requires a hard breach"):
        reward(
            0.0,
            previous_equity=100.0,
            equity=0.0,
            peak_drawdown_pct=100.0,
            daily_drawdown_pct=100.0,
        )


def test_drawdown_growth_reward_breach_penalty_captures_nonpositive_terminal_equity() -> None:
    reward = EquityLogGrowthDrawdownReward()

    result = reward(
        0.0,
        previous_equity=100.0,
        equity=0.0,
        peak_drawdown_pct=100.0,
        daily_drawdown_pct=100.0,
        hard_breach=True,
    )

    assert result == pytest.approx(-0.5 * 100.0 - 1.0 * 100.0 - 10.0)


def test_drawdown_growth_mode_uses_account_drawdowns_and_not_normal_termination_as_breach() -> None:
    count = 40
    index = pd.date_range("2025-01-06 08:00", periods=count, freq="1min")
    close = np.linspace(100.0, 101.0, count)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(count, 100.0),
            "session_id": np.zeros(count, dtype=int),
        },
        index=index,
    )
    features = pd.DataFrame({"close": close}, index=index)
    env = TradingEnv(
        bars,
        features,
        obs_window=10,
        reward_mode="equity_log_growth_drawdown",
        equity_log_growth_scale=100.0,
        equity_log_growth_peak_dd_weight=0.5,
        equity_log_growth_daily_dd_weight=1.0,
        equity_log_growth_breach_penalty=-10.0,
    )
    assert isinstance(env.reward_fn, EquityLogGrowthDrawdownReward)

    before = float(env.account.equity)
    env.account.close_trade(-80.0)
    after = float(env.account.equity)
    env.equity_curve.append(after)
    result = env._calculate_reward(
        -80.0,
        env._bar_at(0),
        env._feature_row_at(0),
        done=True,
        truncated=False,
        hard_breach=False,
    )

    drawdown_pct = (before - after) / before * 100.0
    expected = 100.0 * np.log(after / before) - 0.5 * drawdown_pct - drawdown_pct
    assert result == pytest.approx(expected)
    assert env.reward_fn.last_parts["breach"] == 0.0


def test_r0_selected_episode_truncation_eod_no_trade_and_gamma_discounting() -> None:
    # Two short NY sessions so EOD closeout, full-split truncation, and hard breach
    # are all exercised end-to-end through TradingEnv.step.
    index = pd.date_range("2025-01-06 14:30", periods=16, freq="1min", tz="UTC")
    session_ids = np.asarray([0] * 12 + [1] * 4, dtype=int)
    close = np.asarray(
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 101.0, 102.0, 102.0]
        + [102.0, 102.0, 102.0, 102.0]
    )
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(len(index), 100.0),
            "session_id": session_ids,
            "session": ["ny"] * len(index),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "close": close,
            "atr_5": np.full(len(index), 1.0),
            "atr_14": np.full(len(index), 1.0),
            "last_swing_low": np.full(len(index), 99.0),
            "last_swing_high": np.full(len(index), 105.0),
        },
        index=index,
    )

    # 1. Always-flat path: truncated at data end, never terminated, zero total reward.
    flat_env = TradingEnv(
        bars,
        features,
        obs_window=4,
        reward_mode="equity_log_growth",
        equity_log_growth_scale=100.0,
        direction_only_actions=True,
        block_overnight=True,
        strict_research_eligibility=True,
        episodic=False,
    )
    flat_env.reset(seed=42)
    flat_rewards: list[float] = []
    done = False
    truncated = False
    info: dict[str, object] = {}
    while not (done or truncated):
        _, r, done, truncated, info = flat_env.step(0)
        flat_rewards.append(float(r))
    assert not done
    assert truncated
    assert sum(flat_rewards) == pytest.approx(0.0)
    flat_ep = cast(dict[str, Any], info["episode_equity"])
    assert flat_ep["completed_data_split"] is True
    assert flat_ep["episode_end_reason"] == "data_end"

    # 2. Active trade path with EOD closeout: undiscounted sum telescopes; gamma=0.995 does not.
    active_env = TradingEnv(
        bars,
        features,
        obs_window=4,
        reward_mode="equity_log_growth",
        equity_log_growth_scale=100.0,
        direction_only_actions=True,
        block_overnight=True,
        strict_research_eligibility=True,
        episodic=False,
        risk_frac_range=(0.01, 0.01),
        min_lot=0.01,
        max_lot=10.0,
    )
    active_env.reset(seed=42)
    active_rewards: list[float] = []
    done = False
    truncated = False
    first = True
    while not (done or truncated):
        action = 1 if first else 0
        first = False
        _, r, done, truncated, info = active_env.step(action)
        active_rewards.append(float(r))
    assert not done
    assert truncated
    assert active_env.position is None
    active_ep = cast(dict[str, Any], info["episode_equity"])
    end_equity = float(active_ep["end_equity"])
    start_equity = float(active_ep["start_equity"])
    undiscounted_total = sum(active_rewards)
    discounted_total = sum((0.995**idx) * val for idx, val in enumerate(active_rewards))
    assert end_equity != pytest.approx(start_equity)
    assert undiscounted_total == pytest.approx(100.0 * np.log(end_equity / start_equity))
    assert discounted_total != pytest.approx(undiscounted_total)

    # 3. Hard breach path: terminates with done=True, truncated=False, episode_end_reason="risk_breach".
    adverse_close = np.asarray(
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 80.0, 80.0, 80.0, 80.0]
        + [80.0, 80.0, 80.0, 80.0]
    )
    adverse_bars = bars.copy()
    adverse_bars["open"] = adverse_close
    adverse_bars["high"] = adverse_close + 0.1
    adverse_bars["low"] = adverse_close - 0.1
    adverse_bars["close"] = adverse_close
    breach_env = TradingEnv(
        adverse_bars,
        features,
        initial_balance=10_000.0,
        obs_window=4,
        reward_mode="equity_log_growth",
        equity_log_growth_scale=100.0,
        direction_only_actions=True,
        block_overnight=True,
        strict_research_eligibility=True,
        episodic=True,
        risk_frac_range=(0.01, 0.01),
        min_lot=10.0,
        max_lot=100.0,
        guardrail_kwargs={
            "max_loss_limit_initial_pct": 0.01,
            "daily_loss_limit_pct": 0.01,
            "soft_daily_loss_limit_pct": 0.01,
            "soft_max_loss_limit_initial_pct": 0.01,
        },
    )
    breach_env.reset(seed=42)
    breach_rewards: list[float] = []
    done = False
    truncated = False
    first = True
    while not (done or truncated):
        action = 1 if first else 0
        first = False
        _, r, done, truncated, info = breach_env.step(action)
        breach_rewards.append(float(r))
    assert done
    assert not truncated
    breach_ep = cast(dict[str, Any], info["episode_equity"])
    assert breach_ep["episode_end_reason"] == "risk_breach"
    assert sum(breach_rewards) == pytest.approx(
        100.0 * np.log(float(breach_ep["end_equity"]) / 10_000.0)
    )
