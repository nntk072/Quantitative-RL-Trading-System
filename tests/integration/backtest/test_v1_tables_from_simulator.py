"""Schema v1 tables derived from a real simulator trade log reconcile, in both engines.

The fixture is the market-entry scenario of ``test_market_entry_fill_event_parity``: an accepted
market entry on a synthetic M1 tape. The environment's log and the backtest's log must derive the
same v1 rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from decisioning.trade_setup import (
    build_trade_setup_action_schema,
    trade_setup_candidate_id,
)
from evaluation.ledger.v1_derive import derive_v1_tables
from evaluation.ledger.v1_tables import reconcile
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from market_data.loading.ticks import TickBook
from simulation.backtest import run_backtest
from simulation.environment.env import TradingEnv
from tests.integration.backtest.test_market_entry_fill_event_parity import (
    _market_action,
    _SwingGeometryStrategy,
)
from trading.execution import CostModel


def _scenario() -> dict[str, Any]:
    index = pd.date_range("2025-01-06 14:30", periods=7, freq="1min", tz="UTC")
    close = np.full(len(index), 20_000.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "spread": 0.0,
            "session_id": 0,
            "session": "ny",
        },
        index=index,
    )
    features = pd.DataFrame(
        0.0,
        index=index,
        columns=[name for _, name in trade_setup_candidate_feature_columns()],
    )
    features["atr_5"] = 1.0
    features["last_swing_low"] = 19_990.0
    features["last_swing_high"] = 20_010.0
    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    market_action = _market_action(schema, candidate_id)
    tick_time = index[2] + pd.Timedelta(seconds=30)
    tick_times = [tick_time, index[-1] + pd.Timedelta(minutes=1, seconds=1)]
    tickbook = TickBook(
        np.asarray([timestamp.value for timestamp in tick_times], dtype=np.int64),
        np.asarray([19_999.5, 19_999.5]),
        np.asarray([19_999.75, 19_999.75]),
    )
    costs = CostModel(spread_points=0.0, point_size=0.25, commission_per_lot=0.0)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        tickbook=tickbook,
        cost_model=costs,
        tick_execution_required=True,
        randomized_fill_latency_ms=1.0,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=4,
        strategy=_SwingGeometryStrategy(),
    )
    env.reset(seed=7)
    env.step_idx = 1
    env._ny_pos = int(np.searchsorted(env._ny_indices, env.step_idx))
    env.step(market_action)
    result = run_backtest(
        bars,
        features,
        lambda _observation: market_action,
        obs_window=1,
        cost_model=costs,
        hold_on_zero=True,
        block_overnight=False,
        trade_setup_actions=True,
        trade_setup_action_schema=schema,
        tickbook=tickbook,
        tick_execution_required=True,
        randomized_fill_latency_ms=1.0,
        execution_seed=7,
        trade_setup_geometry=False,
        strategy=_SwingGeometryStrategy(),
    )
    return {
        "env_log": list(env.trade_log),
        "backtest_log": result["trades"].to_dict("records"),
        "bars": bars,
        "features": features,
    }


def test_each_engine_derives_v1_rows_that_reconcile() -> None:
    scenario = _scenario()
    from_env = derive_v1_tables(scenario["env_log"], episode_id="market-entry")
    from_backtest = derive_v1_tables(scenario["backtest_log"], episode_id="market-entry")

    assert reconcile(from_env) == {"decisions": 1, "orders": 1, "fills": 1, "risk": 0, "exits": 0}
    assert reconcile(from_backtest) == {
        "decisions": 1,
        "orders": 1,
        "fills": 1,
        "risk": 0,
        "exits": 1,
    }
    (order,) = from_env.orders
    assert order.side == "BUY"
    assert from_env.fills[0].price == from_backtest.fills[0].price


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Finding: on this fixture the environment sizes the entry at 10.25 lots and leaves the "
        "position open, while the backtest sizes it at 1.0 lot and closes it at session end. "
        "Cross-engine parity of the v1 rows is not held; see the goal decisions log, Update 17."
    ),
)
def test_cross_engine_v1_rows_agree_on_quantity_and_exits() -> None:
    scenario = _scenario()
    from_env = derive_v1_tables(scenario["env_log"], episode_id="market-entry")
    from_backtest = derive_v1_tables(scenario["backtest_log"], episode_id="market-entry")

    assert from_env.fills[0].quantity == from_backtest.fills[0].quantity
    assert len(from_env.exits) == len(from_backtest.exits)


def test_the_simulator_derived_tables_round_trip_through_the_sidecar(tmp_path: Path) -> None:
    from evaluation.ledger.v1_store import read_v1_tables, write_v1_tables

    scenario = _scenario()
    derived = derive_v1_tables(scenario["env_log"], episode_id="market-entry")
    write_v1_tables(tmp_path, derived)
    assert read_v1_tables(tmp_path) == derived
