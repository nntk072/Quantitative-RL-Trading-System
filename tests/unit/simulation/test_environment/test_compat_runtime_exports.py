"""Compatibility modules export the environment mixin they are named for."""

from __future__ import annotations

import importlib

import pytest

from simulation.environment.diagnostics.runtime import DiagnosticsRuntimeMixin
from simulation.environment.entries.action_intent import ActionIntentRuntimeMixin
from simulation.environment.entries.execution import EntryExecutionRuntimeMixin
from simulation.environment.entries.funnel import EntryFunnelRuntimeMixin
from simulation.environment.entries.lifecycle import EntryRuntimeMixin
from simulation.environment.entries.orders import EntryOrderRuntimeMixin
from simulation.environment.exits.ema import EmaExitRuntimeMixin


@pytest.mark.parametrize(
    ("module", "name", "target"),
    [
        ("action_intent_runtime", "ActionIntentRuntimeMixin", ActionIntentRuntimeMixin),
        ("diagnostics_runtime", "DiagnosticsRuntimeMixin", DiagnosticsRuntimeMixin),
        ("ema_exit_runtime", "EmaExitRuntimeMixin", EmaExitRuntimeMixin),
        ("entry_execution_runtime", "EntryExecutionRuntimeMixin", EntryExecutionRuntimeMixin),
        ("entry_funnel_runtime", "EntryFunnelRuntimeMixin", EntryFunnelRuntimeMixin),
        ("entry_order_runtime", "EntryOrderRuntimeMixin", EntryOrderRuntimeMixin),
        ("entry_runtime", "EntryRuntimeMixin", EntryRuntimeMixin),
    ],
)
def test_compatibility_module_exports_its_mixin(module: str, name: str, target: type) -> None:
    exported = importlib.import_module(f"simulation.environment.{module}")
    assert exported.__all__ == [name]
    assert getattr(exported, name) is target
