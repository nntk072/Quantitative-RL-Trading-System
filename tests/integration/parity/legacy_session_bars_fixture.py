"""Generator of the legacy-clock session bars fixture (D-8, the real environment calendar under each model).

For the golden tape, the wall-clock label of each bar (its naive wall time in the index timezone) and the
session bars the environment's resolver selects under each legacy source clock, with the session window
08:30 to 15:00 in America/Chicago. Regenerate with ``QRL_REGENERATE_LEGACY_SESSION_F64_FIXTURE=1``.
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
    / "legacy_session_bars_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_LEGACY_SESSION_F64_FIXTURE"
MODELS = ("europe_helsinki", "ftmo_mt5_us_dst")


def build_document() -> dict[str, Any]:
    env = _make_env(seed=42)
    wall_seconds = [int(pd.Timestamp(v).tz_localize(None).timestamp()) for v in env.bars.index]
    models: dict[str, Any] = {}
    for model in MODELS:
        env._source_clock_model = model
        env._session_timezone = "America/Chicago"
        env._session_start = "08:30"
        env._session_end = "15:00"
        try:
            indices = [int(i) for i in env._resolve_ny_indices(env.bars)]
            models[model] = {"indices": indices}
        except Exception as exc:  # the environment refuses the tape under this clock
            models[model] = {"refused": type(exc).__name__}
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._resolve_ny_indices under the legacy clock models",
        "wall_seconds": wall_seconds,
        "session": {"start": "08:30", "end": "15:00", "timezone": "America/Chicago"},
        "models": models,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
