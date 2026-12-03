"""Real ``TradingEnv`` position tapes for the NATIVE-ENVIRONMENT open items 6 and 7.

Item 7: the Python open P&L is the broker unrealised P&L (``trading.execution.broker``
``mark_to_market``: bid for a long, ask for a short, no commission) and it closes the identity
``equity = balance + open_pnl``. Both are checked at every step of a real position tape.

Item 6: ``StepAccountingRuntimeMixin._liquidate_position_at_episode_end`` closes an open position at
the bar close quote through the same adverse tick fill and executable side as every other market
exit. It is called directly here on an open position. The session-end forced close of
``episode_runtime`` is the path the golden tape actually exercises; it is recorded, not compared.

The native kernel uses integer price ticks and integer lot steps, while the real environment uses
fractional prices and lots (for example 5.91 lots on the golden tape). Numerical equality of a
terminal close between the two is therefore not testable here; that residual is recorded in the
ledger entry, not hidden.
"""

from __future__ import annotations

from typing import Any

import pytest

from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env
from trading.execution.quotes import adverse_tick_fill_quote

TOLERANCE = 1e-6


def _open_long_at_bar_60() -> TradingEnv:
    env = _make_env(seed=42)
    env.reset(seed=42)
    env.step(1)
    return env


def _broker_unrealised(env: TradingEnv, bid: float, ask: float) -> float:
    """Broker unrealised P&L of the open position at the quote, as ``mark_to_market`` values it."""
    position: Any = env.position
    mark = bid if position.direction == 1 else ask
    return float(
        (mark - position.entry_price)
        * position.direction
        * position.size
        * env.contract_size
        * env.cost_model.point_value
    )


def test_open_pnl_is_broker_unrealised_and_closes_equity_identity_on_a_real_tape() -> None:
    env = _open_long_at_bar_60()
    checked = 0
    worst_identity = 0.0
    worst_broker = 0.0
    entry_observed = False
    while env.position is not None:
        # The entry step values the fresh position at the open quote of its fill bar. Later steps
        # value it at the close quote of the bar before the decision index: the real environment
        # marks one bar behind the decision index (see the ledger divergence on mark timing).
        if not entry_observed:
            bid, ask = env._bar_open_quote(env._bar_at(env.step_idx))
            entry_observed = True
        else:
            bid, ask = env._bar_quote(env._bar_at(env.step_idx - 1))
        expected = _broker_unrealised(env, bid, ask)
        open_pnl = float(env.account.open_pnl)
        identity = float(env.account.equity) - float(env.account.balance) - open_pnl
        worst_identity = max(worst_identity, abs(identity))
        worst_broker = max(worst_broker, abs(open_pnl - expected))
        assert open_pnl == pytest.approx(expected, abs=TOLERANCE)
        assert identity == pytest.approx(0.0, abs=TOLERANCE)
        checked += 1
        _, _, done, truncated, _ = env.step(0)
        if done or truncated:
            break
    assert checked >= 10, "the tape must hold the position for several steps"
    # Residuals are small against the 100k account; the observed maxima are kept in the ledger.
    assert worst_identity <= TOLERANCE
    assert worst_broker <= TOLERANCE


def test_closed_trade_pnl_equals_the_fill_price_difference_on_a_real_tape() -> None:
    env = _open_long_at_bar_60()
    while env.position is not None:
        _, _, done, truncated, _ = env.step(0)
        if done or truncated:
            break
    closes = [t for t in env.trade_log if t.get("type") in ("close", "eod_close")]
    assert closes, "the golden tape closes the position before its last bar"
    final = closes[-1]
    entry_fill = next(t for t in env.trade_log if t.get("type") == "open")
    gross = (float(final["price"]) - float(entry_fill["price"])) * float(entry_fill["lots"])
    gross *= env.contract_size * env.cost_model.point_value
    assert float(final["pnl"]) == pytest.approx(gross, abs=TOLERANCE)
    assert env.position is None


def test_liquidate_at_episode_end_closes_at_adverse_bar_close_quote() -> None:
    env = _open_long_at_bar_60()
    env.step(0)
    env.step(0)
    assert env.position is not None
    index = env.step_idx
    bar = env._bar_at(index)
    bar_time = env.bars.index[index]
    position = env.position
    bid, ask = env._bar_quote(bar)
    adjusted = adverse_tick_fill_quote(
        (bid, ask),
        int(position.direction),
        float(env.tick_fill_slippage_points),
        opening=False,
    )
    expected_price = env.cost_model.fill_price(adjusted[0], adjusted[1], -int(position.direction))

    entry_price = float(position.entry_price)
    size = float(position.size)
    before = len(env.trade_log)
    env._liquidate_position_at_episode_end(bar, bar_time, reason="data_end")

    assert len(env.trade_log) == before + 1
    record = env.trade_log[-1]
    assert record["type"] == "eod_close"
    assert record["reason"] == "data_end"
    assert record["fill_quote_source"] == "terminal_bar_close"
    assert float(record["price"]) == pytest.approx(float(expected_price), abs=TOLERANCE)
    assert env.position is None
    assert record["pnl"] == pytest.approx(
        (float(record["price"]) - entry_price)
        * size
        * env.contract_size
        * env.cost_model.point_value,
        abs=TOLERANCE,
    )


def test_session_end_flatten_is_a_separate_path_not_the_episode_end_helper() -> None:
    """The golden tape closes at session end through ``episode_runtime``, not the helper compared above."""
    env = _open_long_at_bar_60()
    while env.position is not None:
        _, _, done, truncated, _ = env.step(0)
        if done or truncated:
            break
    closes = [t for t in env.trade_log if t.get("type") == "eod_close"]
    assert closes
    assert closes[-1]["reason"] == "session_end"
    assert closes[-1]["fill_quote_source"] == "bar_close"


def test_kernel_oracle_marks_open_pnl_at_the_current_bar_close_pinned_divergence() -> None:
    """Pinned divergence (item 6 and 7 residual): the native kernel marks an open position at the
    close of the decision bar; the real environment marks it at the close of the bar before the
    decision index. The mirror oracle is checked here on a fixture short tape: the open-P&L change of
    each step equals the close-to-close change of the current bar, which the real tape does not do.
    """
    from tests.unit.native_environment.env_differential_cases import build_cases
    from tests.unit.native_environment.reference_env_oracle import ReferenceEnvironment

    case = next(c for c in build_cases() if c["name"] == "short_stop_then_long_reentry")
    env = ReferenceEnvironment(case)
    previous_pnl = 0.0
    previous_lots = 0
    tracked = 0
    for action in case["actions"][:4]:
        record = env.step(action)
        index = record["decision_index"]
        pnl = (env.equity - env.balance_cents()) / 100.0
        # Only steps where the short was open before and after: the entry step carries its spread.
        if env.oracle.lots == -1 and previous_lots == -1:
            # One short lot: 25 cents per tick, tick 0.25 price. Opposite to the close move.
            close_move_ticks = case["bars"][index]["close"] - case["bars"][index - 1]["close"]
            assert pnl - previous_pnl == pytest.approx(-0.25 * close_move_ticks, abs=1e-9)
            tracked += 1
        previous_pnl = pnl
        previous_lots = env.oracle.lots
    assert tracked >= 1
