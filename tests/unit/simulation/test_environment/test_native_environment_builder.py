"""The native environment builder: whole-unit mapping and the multi-symbol manager (NATIVE-ENVIRONMENT, D-82, D-83).

These tests use no compiled extension: the unit helpers and the manager's routing are plain Python.
"""

from __future__ import annotations

from typing import Any

import pytest

from simulation.environment.native_environment_builder import (
    MultiSymbolNativeEpisode,
    NativeBuildRefused,
    _cents,
    _whole,
)


class _FakeEpisode:
    """Records the actions it receives and returns a tuple shaped like ``NativeEpisode.step``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.received: list[Any] = []

    def reset(self, seed: int | None = None) -> dict[str, str]:
        return {"symbol": self.name, "seed": str(seed)}

    def step(self, action: Any) -> tuple[str, float, bool, bool, dict[str, Any]]:
        self.received.append(action)
        return (self.name, float(action), False, False, {"symbol": self.name})


def test_whole_accepts_integral_values_and_refuses_fractional_ones_by_name() -> None:
    assert _whole(2.0, "lot steps") == 2
    with pytest.raises(NativeBuildRefused) as refusal:
        _whole(0.3, "lot steps")
    assert refusal.value.reason == "lot_resolution"


def test_cents_refuses_a_fraction_of_a_cent_rather_than_rounding_it() -> None:
    assert _cents(1.25, "commission") == 12_500
    with pytest.raises(NativeBuildRefused) as refusal:
        _cents(0.000001, "commission")
    assert refusal.value.reason == "cents_resolution"


def _fake_episodes() -> dict[str, Any]:
    return {"US100": _FakeEpisode("US100"), "US500": _FakeEpisode("US500")}


def test_multi_symbol_routes_each_symbol_its_own_action() -> None:
    episodes = _fake_episodes()
    manager = MultiSymbolNativeEpisode(episodes)
    results = manager.step({"US100": 3, "US500": 7})
    assert results["US100"][1] == 3.0
    assert results["US500"][1] == 7.0
    assert episodes["US100"].received == [3]
    assert episodes["US500"].received == [7]


def test_multi_symbol_refuses_a_missing_or_extra_symbol_action() -> None:
    manager = MultiSymbolNativeEpisode(_fake_episodes())
    with pytest.raises(ValueError):
        manager.step({"US100": 0})
    with pytest.raises(ValueError):
        manager.step({"US100": 0, "US500": 0, "EURUSD": 0})


def test_multi_symbol_needs_at_least_one_symbol() -> None:
    with pytest.raises(ValueError):
        MultiSymbolNativeEpisode({})


def test_multi_symbol_reset_returns_each_symbols_observation() -> None:
    manager = MultiSymbolNativeEpisode(_fake_episodes())
    observed = manager.reset(seed=5)
    assert observed == {
        "US100": {"symbol": "US100", "seed": "5"},
        "US500": {"symbol": "US500", "seed": "5"},
    }
