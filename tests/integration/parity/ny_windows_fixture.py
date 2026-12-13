"""Generator of the session-window fixture (D-8): the environment's session bars for several Chicago windows.

For each window the golden environment's ``_resolve_ny_indices`` is recomputed with the session start
and end set to that window. The Rust calendar must reproduce each list. Regenerate with
``QRL_REGENERATE_NY_WINDOWS_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "ny_windows_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NY_WINDOWS_F64_FIXTURE"
WINDOWS = [
    ("08:30", "15:00"),
    ("08:30", "10:00"),
    ("09:00", "14:00"),
    ("07:30", "08:45"),
    ("00:00", "23:59"),
]


def build_document() -> dict[str, Any]:
    env = _make_env(seed=42)
    bar_ns = [int(pd.Timestamp(env._bar_time(i)).value) for i in range(env._n_bars)]
    cases = []
    for start, end in WINDOWS:
        env._session_start = start
        env._session_end = end
        indices = [int(i) for i in env._resolve_ny_indices(env.bars)]
        cases.append({"start": start, "end": end, "indices": indices})
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._resolve_ny_indices over session windows (America/Chicago, native)",
        "bar_time_ns": bar_ns,
        "windows": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
