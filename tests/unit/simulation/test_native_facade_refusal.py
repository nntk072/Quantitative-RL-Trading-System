"""The native facade refuses unported configurations by name; the default path is unchanged (NATIVE-ENVIRONMENT)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from simulation.environment.env import TradingEnv
from simulation.environment.native_environment_builder import NativeBuildRefused, _cents, _whole
from simulation.environment.native_facade import (
    FILL_LATENCY_BARS,
    POSITION_GUARDS,
    REPEATED_PAYOUT,
    STOP_MODE_STATE_MACHINE,
    TAKE_PROFIT_MODE,
    TICK_EXECUTION,
    refusals,
    variant_refusals,
)
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)

CLASSIFICATION = (
    Path(__file__).resolve().parents[3]
    / "planning"
    / "native_modernization"
    / "facade_classification.json"
)


def _env(**kwargs: Any) -> TradingEnv:
    bars = _make_deterministic_bars()
    return TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        **kwargs,
    )


def test_default_environment_is_not_native() -> None:
    assert _env().native_environment is False


def test_native_flag_refuses_by_name_when_the_builder_cannot_represent_the_environment() -> None:
    # Fill latency is refused before any qrl_native import, so the test does not depend on the extension being built.
    with pytest.raises(NotImplementedError) as info:
        _env(native_environment=True, fill_latency_bars=1)
    assert "native_environment=True refuses" in str(info.value)
    assert str(info.value).endswith("fill_latency_bars")


@pytest.mark.parametrize("block_overnight", [True, False])
def test_both_overnight_modes_are_ported_and_not_named(block_overnight: bool) -> None:
    assert not refusals(_env(block_overnight=block_overnight))


_PORTED: dict[str, Any] = {
    "observation_schema_version": "account-state-v1",
    "entry_state_observation": False,
}


def test_variant_refusals_name_tick_execution_only_for_server_side_orders_and_not_the_ported_guards() -> (
    None
):
    # Tick execution is ported; only the server-side protective-order variant stays refused by name.
    assert TICK_EXECUTION not in variant_refusals({}, **_PORTED)
    assert TICK_EXECUTION in variant_refusals(
        {"env.server_side_protective_orders": "true"}, **_PORTED
    )
    named = variant_refusals({"env.server_side_protective_orders": "true"}, **_PORTED)
    assert POSITION_GUARDS not in named
    assert STOP_MODE_STATE_MACHINE not in named


def test_take_profit_and_stop_modes_are_not_named_for_the_discrete_path() -> None:
    named = variant_refusals(
        {"env.allow_agent_tp_mode": "true", "env.allow_agent_sl_mode": "true"}, **_PORTED
    )
    assert TAKE_PROFIT_MODE not in named
    assert STOP_MODE_STATE_MACHINE not in named


def test_fractional_native_units_are_refused_by_name_never_rounded() -> None:
    with pytest.raises(NativeBuildRefused) as lots:
        _whole(0.3, "lot steps")
    assert lots.value.reason == "lot_resolution"
    with pytest.raises(NativeBuildRefused) as cents:
        _cents(0.000001, "commission")
    assert cents.value.reason == "cents_resolution"
    assert _whole(2.0, "lot steps") == 2


def test_bar_fill_latency_is_refused_by_name_until_ported() -> None:
    """A whole-bar entry latency re-places the stop and target at the arrival quote, which the kernel does not do."""
    from types import SimpleNamespace

    assert refusals(SimpleNamespace(fill_latency_bars=1)) == [FILL_LATENCY_BARS]
    assert FILL_LATENCY_BARS not in refusals(SimpleNamespace(fill_latency_bars=0))


def test_repeated_payout_with_dollar_band_is_refused_by_name_until_ported() -> None:
    """The repeated-payout budget is ported for the fixed and dynamic modes; the dollar band is refused by name."""
    from types import SimpleNamespace

    band = SimpleNamespace(repeated_payout_policy=True, risk_mode="dollar_band")
    dynamic = SimpleNamespace(repeated_payout_policy=True, risk_mode="dynamic")
    assert REPEATED_PAYOUT in refusals(band)
    assert REPEATED_PAYOUT not in refusals(dynamic)


def test_newly_ported_features_are_not_refused() -> None:
    """Sweep reward, entry-state observation, account-state-v2, and pattern filter are ported."""
    from types import SimpleNamespace

    assert not refusals(SimpleNamespace(use_sweep_reward=True, trade_pattern_filter=True))
    assert not variant_refusals(
        {"env.use_sweep_reward": "true"},
        observation_schema_version="account-state-v2",
        entry_state_observation=True,
    )
