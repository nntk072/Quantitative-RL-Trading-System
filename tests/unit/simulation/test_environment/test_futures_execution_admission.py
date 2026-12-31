"""Futures execution must fail closed until the complete profile is wired."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from simulation.backtest.event_driven_backtest import run_backtest
from simulation.environment.env import TradingEnv
from simulation.environment.native_environment_builder import (
    NativeBuildRefused,
    native_spec,
)
from simulation.environment.spec import EnvSpec
from simulation.environment.trading_environment_factory import build_eval_common, make_env
from simulation.environment.worker import make_bundle_env
from trading.execution import Broker

_PROFILE_REQUIRED = "futures.*validated execution profile"


def _futures_config() -> SimpleNamespace:
    return SimpleNamespace(data={"asset_class": "futures"})


def test_broker_rejects_futures_without_a_validated_execution_profile() -> None:
    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        Broker(asset_class="futures")


def test_direct_environment_rejects_futures_without_a_validated_execution_profile() -> None:
    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        TradingEnv(bars=None, features=None, asset_class="futures")


def test_environment_factories_reject_futures_before_using_legacy_cost_defaults() -> None:
    config = _futures_config()

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        build_eval_common(config)

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        make_env(pd.DataFrame(), pd.DataFrame(), config, algo="ppo", reward="dsr")


def test_bundle_worker_rejects_futures_before_constructing_legacy_broker() -> None:
    spec = EnvSpec(
        bundle_dir="unused",
        algo="ppo",
        reward="dsr",
        arch="mlp",
        config={"data": {"asset_class": "futures"}},
    )

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        make_bundle_env(spec)


def test_event_backtest_rejects_futures_without_a_validated_execution_profile() -> None:
    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        run_backtest(
            pd.DataFrame(),
            pd.DataFrame(),
            lambda _observation: 0,
            asset_class="futures",
        )


def test_native_builder_refuses_futures_instead_of_emitting_optional_margin_defaults() -> None:
    with pytest.raises(NativeBuildRefused, match=_PROFILE_REQUIRED):
        native_spec(SimpleNamespace(asset_class="futures"), feature_width=1)
