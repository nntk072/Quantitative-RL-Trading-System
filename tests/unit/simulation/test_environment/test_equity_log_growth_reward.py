from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from simulation.environment.env import TradingEnv
from simulation.environment.rewards import (
    REWARD_PART_KEYS,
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
        open_manipulation_bars=0,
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
        open_manipulation_bars=0,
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
        open_manipulation_bars=0,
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


def _room_step(
    reward: EquityLogGrowthDrawdownReward,
    *,
    daily_loss: float = 0.0,
    loss_from_initial: float = 0.0,
    daily_loss_limit: float = 1_000.0,
    max_loss_limit: float = 2_000.0,
    session_id: int | None = None,
) -> float:
    """Step a flat-equity reward so only the room penalties can be nonzero."""
    return reward(
        0.0,
        previous_equity=100.0,
        equity=100.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
        daily_loss=daily_loss,
        daily_loss_limit=daily_loss_limit,
        loss_from_initial=loss_from_initial,
        max_loss_limit=max_loss_limit,
        session_id=session_id,
    )


def _phi(use: float, start: float = 0.5, end: float = 0.8) -> float:
    return (max(0.0, use - start) / (end - start)) ** 2


def test_room_penalties_default_off_and_ignore_limits() -> None:
    reward = EquityLogGrowthDrawdownReward()
    # Weights default to zero, so even unusable limits are never read.
    assert _room_step(reward, daily_loss=900.0, daily_loss_limit=0.0, max_loss_limit=0.0) == 0.0
    assert reward.last_parts["daily_room"] == 0.0
    assert reward.last_parts["max_loss_room"] == 0.0
    explicit = EquityLogGrowthDrawdownReward(daily_room_weight=0.0, max_loss_room_weight=0.0)
    legacy = EquityLogGrowthDrawdownReward()
    kwargs: dict[str, Any] = {
        "previous_equity": 101.0,
        "equity": 100.0,
        "peak_drawdown_pct": 1.0,
        "daily_drawdown_pct": 1.0,
    }
    assert explicit(0.0, **kwargs, daily_loss=900.0, daily_loss_limit=1_000.0) == legacy(
        0.0, **kwargs
    )


def test_room_penalty_is_zero_until_start_fraction() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0, max_loss_room_weight=1.0)
    assert _room_step(reward, daily_loss=250.0, loss_from_initial=500.0) == 0.0
    assert _room_step(reward, daily_loss=500.0, loss_from_initial=1_000.0) == 0.0
    assert reward.last_parts["daily_room"] == 0.0
    assert reward.last_parts["max_loss_room"] == 0.0
    assert _room_step(reward, daily_loss=501.0) < 0.0


def test_room_penalty_is_convex_in_used_fraction() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    first = _room_step(reward, daily_loss=600.0)
    middle = _room_step(reward, daily_loss=800.0)
    last = _room_step(reward, daily_loss=1_000.0)
    assert first == pytest.approx(-_phi(0.6))
    assert middle == pytest.approx(-(_phi(0.8) - _phi(0.6)))
    assert last == pytest.approx(-(_phi(1.0) - _phi(0.8)))
    # Equal 0.2 steps in used fraction cost more as the room shrinks.
    assert abs(last) > abs(middle)
    assert reward.last_parts["daily_room"] == pytest.approx(last)


def test_room_potential_is_one_at_end_and_keeps_growing_to_the_limit() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    assert _room_step(reward, daily_loss=800.0) == pytest.approx(-1.0)
    to_limit = _room_step(reward, daily_loss=1_000.0)
    assert _phi(1.0) > _phi(0.8) == pytest.approx(1.0)
    assert to_limit == pytest.approx(-((0.5 / 0.3) ** 2 - 1.0))
    # Use beyond the limit is clipped to the limit, so no further increase.
    assert _room_step(reward, daily_loss=2_500.0) == 0.0


def test_room_penalty_is_a_high_water_mark_and_reset_clears_it() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=2.0)
    worse = _room_step(reward, daily_loss=600.0)
    assert worse == pytest.approx(-2.0 * _phi(0.6))
    assert _room_step(reward, daily_loss=300.0) == 0.0  # improvement earns nothing
    assert _room_step(reward, daily_loss=600.0) == 0.0  # re-reaching a known level is free
    assert _room_step(reward, daily_loss=700.0) == pytest.approx(-2.0 * (_phi(0.7) - _phi(0.6)))
    reward.reset()
    assert _room_step(reward, daily_loss=600.0) == pytest.approx(worse)


def test_room_penalty_total_is_bounded_by_the_worst_level_despite_wiggles() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    total = sum(_room_step(reward, daily_loss=loss) for loss in (610.0, 590.0) * 50)
    assert total == pytest.approx(-_phi(0.61))


def test_daily_room_high_water_restarts_when_the_session_changes() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    first = _room_step(reward, daily_loss=900.0, session_id=1)
    assert first == pytest.approx(-_phi(0.9))
    assert _room_step(reward, daily_loss=0.0, session_id=1) == 0.0
    assert _room_step(reward, daily_loss=900.0, session_id=1) == 0.0  # same session, no re-charge
    assert _room_step(reward, daily_loss=900.0, session_id=2) == pytest.approx(first)


def test_max_loss_room_high_water_does_not_restart_with_the_session() -> None:
    reward = EquityLogGrowthDrawdownReward(max_loss_room_weight=1.0)
    first = _room_step(reward, loss_from_initial=1_800.0, session_id=1)
    assert first == pytest.approx(-_phi(0.9))
    assert _room_step(reward, loss_from_initial=1_800.0, session_id=2) == 0.0


def test_daily_and_max_loss_room_use_their_own_start_and_end() -> None:
    reward = EquityLogGrowthDrawdownReward(
        daily_room_weight=1.0,
        max_loss_room_weight=1.0,
        daily_room_start=0.1,
        daily_room_end=0.3,
        max_loss_room_start=0.6,
        max_loss_room_end=0.9,
    )
    # Both limits are 30% used: the daily room is past its end, the max-loss room is below its start.
    _room_step(reward, daily_loss=300.0, loss_from_initial=600.0)
    assert reward.last_parts["daily_room"] == pytest.approx(-1.0)
    assert reward.last_parts["max_loss_room"] == 0.0
    # Max-loss room at 90% reaches its own end potential of one, independent of the daily room.
    _room_step(reward, daily_loss=300.0, loss_from_initial=1_800.0)
    assert reward.last_parts["daily_room"] == 0.0
    assert reward.last_parts["max_loss_room"] == pytest.approx(-1.0)
    assert reward.daily_room_start == 0.1
    assert reward.max_loss_room_end == 0.9


def test_max_loss_room_is_independent_of_daily_room() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0, max_loss_room_weight=3.0)
    _room_step(reward, daily_loss=900.0, loss_from_initial=200.0)
    assert reward.last_parts["daily_room"] == pytest.approx(-_phi(0.9))
    assert reward.last_parts["max_loss_room"] == 0.0
    total = _room_step(reward, daily_loss=900.0, loss_from_initial=1_600.0)
    assert reward.last_parts["daily_room"] == 0.0
    assert reward.last_parts["max_loss_room"] == pytest.approx(-3.0 * _phi(0.8))
    assert total == pytest.approx(sum(reward.last_parts.values()))
    only_max = EquityLogGrowthDrawdownReward(max_loss_room_weight=1.0)
    _room_step(only_max, daily_loss=1_000.0, loss_from_initial=1_800.0)
    assert only_max.last_parts["daily_room"] == 0.0
    assert only_max.last_parts["max_loss_room"] == pytest.approx(-_phi(0.9))


def test_room_penalty_additive_with_breach_penalty() -> None:
    reward = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    result = reward(
        0.0,
        previous_equity=100.0,
        equity=100.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
        hard_breach=True,
        daily_loss=1_000.0,
        daily_loss_limit=1_000.0,
    )
    assert result == pytest.approx(-_phi(1.0) - 10.0)
    assert reward.last_parts["breach"] == -10.0


@pytest.mark.parametrize("limit", [0.0, -5.0, float("nan"), float("inf"), None])
def test_room_penalty_requires_finite_positive_limit(limit: float | None) -> None:
    daily = EquityLogGrowthDrawdownReward(daily_room_weight=1.0)
    with pytest.raises(ValueError, match="daily room"):
        daily(
            0.0,
            previous_equity=100.0,
            equity=100.0,
            peak_drawdown_pct=0.0,
            daily_drawdown_pct=0.0,
            daily_loss=100.0,
            daily_loss_limit=limit,
        )
    maxloss = EquityLogGrowthDrawdownReward(max_loss_room_weight=1.0)
    with pytest.raises(ValueError, match="max_loss room"):
        maxloss(
            0.0,
            previous_equity=100.0,
            equity=100.0,
            peak_drawdown_pct=0.0,
            daily_drawdown_pct=0.0,
            loss_from_initial=100.0,
            max_loss_limit=limit,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"daily_room_weight": -0.1},
        {"max_loss_room_weight": -1.0},
        {"daily_room_weight": float("nan")},
        {"max_loss_room_weight": True},
        {"daily_room_start": -0.1},
        {"daily_room_start": 1.0},
        {"daily_room_start": True},
        {"daily_room_start": 0.5, "daily_room_end": 0.5},
        {"daily_room_start": 0.6, "daily_room_end": 0.5},
        {"daily_room_end": 1.2},
        {"daily_room_end": float("inf")},
        {"max_loss_room_start": -0.1},
        {"max_loss_room_start": 0.9, "max_loss_room_end": 0.9},
        {"max_loss_room_end": 1.2},
        {"max_loss_room_end": float("nan")},
    ],
)
def test_room_penalty_constructor_rejects_invalid_parameters(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EquityLogGrowthDrawdownReward(**kwargs)


def test_drawdown_growth_env_reports_daily_room_after_losing_trade() -> None:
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
        open_manipulation_bars=0,
        reward_mode="equity_log_growth_drawdown",
        equity_log_growth_scale=100.0,
        equity_log_growth_peak_dd_weight=0.0,
        equity_log_growth_daily_dd_weight=0.0,
        equity_log_growth_daily_room_weight=2.0,
        equity_log_growth_max_loss_room_weight=0.0,
        equity_log_growth_daily_room_start=0.5,
        equity_log_growth_daily_room_end=0.8,
        equity_log_growth_max_loss_room_start=0.5,
        equity_log_growth_max_loss_room_end=0.8,
    )
    assert isinstance(env.reward_fn, EquityLogGrowthDrawdownReward)
    assert env.reward_fn.daily_room_weight == 2.0

    loss = 0.6 * float(env.guardrails.daily_limit_for(env.account))
    before = float(env.account.equity)
    env.account.close_trade(-loss)
    after = float(env.account.equity)
    env.equity_curve.append(after)
    result = env._calculate_reward(
        -loss,
        env._bar_at(0),
        env._feature_row_at(0),
        done=False,
        truncated=False,
        hard_breach=False,
    )

    expected_room = -2.0 * _phi(0.6)
    assert env.reward_fn.last_parts["daily_room"] == pytest.approx(expected_room)
    assert env.reward_fn.last_parts["daily_room"] < 0.0
    assert env.reward_fn.last_parts["max_loss_room"] == 0.0
    assert result == pytest.approx(100.0 * np.log(after / before) + expected_room)


def _friction_step(
    reward: EquityLogGrowthDrawdownReward,
    count: int | None,
    session_id: int | None = 0,
) -> float:
    return reward(
        0.0,
        previous_equity=100.0,
        equity=100.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
        session_id=session_id,
        session_entry_count=count,
    )


def test_entry_friction_defaults_off_and_reads_no_count() -> None:
    reward = EquityLogGrowthDrawdownReward()
    assert reward.entry_friction_weight == 0.0
    assert reward.entry_friction_free == 2
    # A weight of zero never reads the count, so even an invalid one is ignored.
    assert _friction_step(reward, 50) == 0.0
    assert reward.last_parts["entry_friction"] == 0.0
    assert _friction_step(EquityLogGrowthDrawdownReward(entry_friction_weight=1.0), None) == 0.0
    kwargs: dict[str, Any] = {
        "previous_equity": 101.0,
        "equity": 100.0,
        "peak_drawdown_pct": 1.0,
        "daily_drawdown_pct": 1.0,
    }
    legacy = EquityLogGrowthDrawdownReward()
    explicit = EquityLogGrowthDrawdownReward(entry_friction_weight=0.0)
    assert explicit(0.0, **kwargs, session_entry_count=7) == legacy(0.0, **kwargs)


def test_entry_friction_charges_only_entries_beyond_the_free_ones() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=0.5, entry_friction_free=2)
    assert _friction_step(reward, 0) == 0.0
    assert _friction_step(reward, 1) == 0.0
    assert _friction_step(reward, 2) == 0.0
    third = _friction_step(reward, 3)
    assert third == pytest.approx(-0.5)
    assert reward.last_parts["entry_friction"] == pytest.approx(-0.5)
    # Repeating the same count charges nothing again.
    assert _friction_step(reward, 3) == 0.0
    assert _friction_step(reward, 4) == pytest.approx(-1.0)
    assert _friction_step(reward, 5) == pytest.approx(-1.5)


def test_entry_friction_charges_each_entry_opened_in_one_step() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=1.0, entry_friction_free=1)
    # Entries 2, 3 and 4 appear at once: 1 + 2 + 3.
    assert _friction_step(reward, 4) == pytest.approx(-6.0)
    assert reward.last_parts["entry_friction"] == pytest.approx(-6.0)


def test_entry_friction_with_zero_free_entries_charges_the_first_entry() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=2.0, entry_friction_free=0)
    assert _friction_step(reward, 1) == pytest.approx(-2.0)
    assert _friction_step(reward, 2) == pytest.approx(-4.0)


def test_entry_friction_ordinal_restarts_when_the_session_changes() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=1.0, entry_friction_free=1)
    assert _friction_step(reward, 3, session_id=0) == pytest.approx(-3.0)
    # The new session starts at ordinal one; two entries already counted before its
    # first reward call are charged on that call: ordinal 2 costs 1.
    assert _friction_step(reward, 2, session_id=1) == pytest.approx(-1.0)
    assert _friction_step(reward, 3, session_id=1) == pytest.approx(-2.0)
    assert _friction_step(reward, 0, session_id=2) == 0.0


def test_entry_friction_reset_clears_state() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=1.0, entry_friction_free=0)
    assert _friction_step(reward, 2) == pytest.approx(-3.0)
    reward.reset()
    assert reward.last_parts["entry_friction"] == 0.0
    assert _friction_step(reward, 2) == pytest.approx(-3.0)


def test_entry_friction_is_part_of_the_reward_split() -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=1.0, entry_friction_free=0)
    total = _friction_step(reward, 1)
    assert total == pytest.approx(sum(reward.last_parts.values()))
    assert reward.last_parts["entry_friction"] == pytest.approx(-1.0)


@pytest.mark.parametrize("count", [-1, True])
def test_entry_friction_rejects_invalid_counts(count: int) -> None:
    reward = EquityLogGrowthDrawdownReward(entry_friction_weight=1.0)
    with pytest.raises(ValueError, match="session_entry_count"):
        _friction_step(reward, count)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_friction_weight": -0.1},
        {"entry_friction_weight": float("nan")},
        {"entry_friction_weight": float("inf")},
        {"entry_friction_weight": True},
        {"entry_friction_free": -1},
        {"entry_friction_free": True},
        {"entry_friction_free": 1.5},
    ],
)
def test_entry_friction_constructor_rejects_invalid_parameters(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EquityLogGrowthDrawdownReward(**kwargs)


def _direction_friction_env(**kwargs: Any) -> TradingEnv:
    count = 40
    index = pd.date_range("2025-01-06 08:00", periods=count, freq="1min")
    close = np.full(count, 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.ones(count),
            "session_id": np.zeros(count, dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "atr_5": np.full(count, 2.0),
            "last_swing_low": np.full(count, 98.0),
            "last_swing_high": np.full(count, 102.0),
        },
        index=index,
    )
    return TradingEnv(
        bars,
        features,
        direction_only_actions=True,
        direction_only_stop_atr_mult=1.5,
        risk_frac_range=(0.01, 0.01),
        rr_ratio_range=(2.0, 2.0),
        obs_window=5,
        open_manipulation_bars=0,
        reward_mode="equity_log_growth_drawdown",
        **kwargs,
    )


def test_drawdown_growth_env_charges_entry_friction_when_an_entry_opens() -> None:
    env = _direction_friction_env(
        max_entries_per_session=10,
        equity_log_growth_entry_friction_weight=0.25,
        equity_log_growth_entry_friction_free=0,
    )
    assert isinstance(env.reward_fn, EquityLogGrowthDrawdownReward)
    assert env.reward_fn.entry_friction_weight == 0.25
    env.reset(seed=0)
    charged = 0.0
    for _ in range(5):
        env.step(1)
        if env.position is not None:
            charged = env.reward_fn.last_parts["entry_friction"]
            break
    assert env.position is not None
    assert charged == pytest.approx(-0.25)
    assert sum(env._session_entry_counts.values()) == 1
    env.step(0)
    assert env.reward_fn.last_parts["entry_friction"] == 0.0


def test_entry_count_is_tracked_when_no_session_cap_is_configured() -> None:
    env = _direction_friction_env(
        max_entries_per_session=0,
        equity_log_growth_entry_friction_weight=1.0,
        equity_log_growth_entry_friction_free=0,
    )
    env.reset(seed=0)
    for _ in range(5):
        env.step(1)
        if env.position is not None:
            break
    assert env.position is not None
    assert env._session_entry_counts == {0: 1}
    assert env.reward_fn.last_parts["entry_friction"] == pytest.approx(-1.0)


def _realized_r_step(
    reward: EquityLogGrowthDrawdownReward, realized_r: float | None, **kwargs: Any
) -> float:
    return reward(
        0.0,
        previous_equity=100.0,
        equity=100.0,
        peak_drawdown_pct=0.0,
        daily_drawdown_pct=0.0,
        realized_r=realized_r,
        **kwargs,
    )


def test_realized_r_defaults_off_and_adds_nothing() -> None:
    reward = EquityLogGrowthDrawdownReward()
    assert reward.realized_r_weight == 0.0
    assert _realized_r_step(reward, 2.5) == 0.0
    assert reward.last_parts["realized_r"] == 0.0
    explicit = EquityLogGrowthDrawdownReward(realized_r_weight=0.0)
    assert _realized_r_step(explicit, -3.0) == 0.0


def test_realized_r_adds_weighted_r_on_a_close_step_only() -> None:
    reward = EquityLogGrowthDrawdownReward(realized_r_weight=0.5)
    assert _realized_r_step(reward, None) == 0.0
    assert reward.last_parts["realized_r"] == 0.0
    assert _realized_r_step(reward, 2.0) == pytest.approx(1.0)
    assert reward.last_parts["realized_r"] == pytest.approx(1.0)
    assert _realized_r_step(reward, -1.0) == pytest.approx(-0.5)
    assert reward.last_parts["realized_r"] == pytest.approx(-0.5)
    assert _realized_r_step(reward, float("nan")) == 0.0
    assert _realized_r_step(reward, None) == 0.0


def test_realized_r_is_part_of_the_reward_split() -> None:
    reward = EquityLogGrowthDrawdownReward(realized_r_weight=2.0)
    total = _realized_r_step(reward, 1.5)
    assert total == pytest.approx(sum(reward.last_parts.values()))
    assert reward.last_parts["realized_r"] == pytest.approx(3.0)
    assert "realized_r" in REWARD_PART_KEYS


@pytest.mark.parametrize(
    "weight", [-0.1, float("nan"), float("inf"), True], ids=["negative", "nan", "inf", "bool"]
)
def test_realized_r_constructor_rejects_invalid_weight(weight: float) -> None:
    with pytest.raises(ValueError):
        EquityLogGrowthDrawdownReward(realized_r_weight=weight)


def test_drawdown_growth_env_passes_weighted_realized_r_on_the_close_step() -> None:
    env = _direction_friction_env(
        max_entries_per_session=10,
        equity_log_growth_realized_r_weight=0.5,
    )
    assert isinstance(env.reward_fn, EquityLogGrowthDrawdownReward)
    assert env.reward_fn.realized_r_weight == 0.5
    env.reset(seed=0)
    opened = False
    for _ in range(5):
        env.step(1)
        if env.position is not None:
            opened = True
            break
    assert opened
    assert env.reward_fn.last_parts["realized_r"] == 0.0
    closed_parts: dict[str, float] | None = None
    for _ in range(30):
        env.step(0)
        if env.position is None:
            closed_parts = dict(env.reward_fn.last_parts)
            break
    assert closed_parts is not None
    closes = [row for row in env.trade_log if str(row.get("type")).endswith("close")]
    assert closes
    assert closed_parts["realized_r"] == pytest.approx(0.5 * float(closes[-1]["realized_r"]))
    assert closed_parts["realized_r"] != 0.0
