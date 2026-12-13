"""Generator of the NY session-boundary fixture (D-8, the real ``TradingEnv`` calendar).

The golden environment's session is America/Chicago 08:30 to 15:00 with the native clock model. The
fixture records every bar instant, the environment's NY index list, and for each NY position the
boundary flag from ``_is_ny_session_boundary``. The Rust calendar must reproduce both. Regenerate with
``QRL_REGENERATE_NY_BOUNDARY_F64_FIXTURE=1``.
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
    / "ny_boundary_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NY_BOUNDARY_F64_FIXTURE"


def build_document() -> dict[str, Any]:
    env = _make_env(seed=42)
    bar_ns = [int(pd.Timestamp(env._bar_time(i)).value) for i in range(env._n_bars)]
    ny = [int(i) for i in env._ny_indices]
    boundaries: list[dict[str, Any]] = []
    for position, index in enumerate(ny):
        env._ny_pos = position
        env.step_idx = index
        boundaries.append(
            {
                "ny_position": position,
                "bar_idx": index,
                "boundary": bool(env._is_ny_session_boundary()),
            }
        )
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv NY calendar (America/Chicago 08:30-15:00, native clock)",
        "session": {"start": "08:30", "end": "15:00", "timezone": "America/Chicago"},
        "bar_time_ns": bar_ns,
        "ny_indices": ny,
        "boundaries": boundaries,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
