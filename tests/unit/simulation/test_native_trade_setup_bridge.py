"""Trade-setup spec and menu columns of the native trade-setup bridge."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from simulation.environment import native_trade_setup_bridge as bridge


def _env(**overrides: object) -> SimpleNamespace:
    schema = SimpleNamespace(
        has_sl_mode=True,
        has_tp_mode=False,
        has_multi_tp=True,
        has_simplex=False,
        has_entry_execution=True,
    )
    values: dict[str, object] = {
        "action_schema": schema,
        "trade_setup_actions": True,
        "strategy_actions": False,
        "risk_frac_range": [0.01, 0.05],
        "allow_ema_exit": True,
        "sl_mode": "atr",
        "tp_mode": "rr",
        "allow_agent_tp_mode": False,
        "sl_mode_defer_threshold": 0.5,
        "tp_mode_defer_threshold": 0.25,
        "limit_order_max_offset_atr": 1.5,
        "limit_order_max_ttl_bars": 7,
        "sl_buffer_pts": 2.0,
        "cost_model": SimpleNamespace(point_size=0.01),
        "_target_timeframes": ["M5", "H1"],
        "rr_ratio_range": (1.0, 3.0),
        "allow_multi_tp": True,
        "allow_simplex": False,
        "ema_runner_fraction": 0.5,
        "limit_order_require_trade_through": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_spec_refuses_environment_without_a_trade_setup_schema() -> None:
    with pytest.raises(ValueError, match="requires env.trade_setup_actions"):
        bridge.trade_setup_spec(_env(action_schema=None))
    with pytest.raises(ValueError, match="requires env.trade_setup_actions"):
        bridge.trade_setup_spec(_env(trade_setup_actions=False, strategy_actions=False))


def test_spec_declares_schema_flags_entry_limits_and_placement() -> None:
    spec = bridge.trade_setup_spec(_env())

    assert spec["has_sl_mode"] is True
    assert spec["has_tp_mode"] is False
    assert spec["has_multi_tp"] is True
    assert spec["has_simplex"] is False
    assert spec["has_entry_execution"] is True
    assert spec["params"]["entry_limits"] == {"max_offset_atr": 1.5, "max_ttl_bars": 7}
    assert spec["params"]["risk_frac_range"] == (0.01, 0.05)
    assert spec["placement"]["price_increment"] == 0.01
    assert spec["placement"]["target_front_run_pts"] == 0.0
    assert spec["placement"]["htf"] == ["M5", "H1"]
    assert spec["placement"]["rr_bounds"] == (1.0, 3.0)


def test_spec_omits_entry_limits_without_entry_execution_and_accepts_strategy_schema() -> None:
    schema = SimpleNamespace(
        has_sl_mode=True,
        has_tp_mode=True,
        has_multi_tp=False,
        has_simplex=True,
    )
    spec = bridge.trade_setup_spec(
        _env(action_schema=schema, trade_setup_actions=False, strategy_actions=True)
    )

    assert spec["has_entry_execution"] is False
    assert spec["params"]["entry_limits"] is None


def test_menu_columns_follow_the_row_order_and_truncate_decision_time() -> None:
    row = SimpleNamespace(
        index={"b": 1, "a": 0},
        _values=np.array([2.5, 1.0]),
        decision_at_ms=1234.9,
    )

    columns, decision_ms = bridge._menu_columns(_env(), row)

    assert columns == [("a", 2.5), ("b", 1.0)]
    assert decision_ms == 1234
