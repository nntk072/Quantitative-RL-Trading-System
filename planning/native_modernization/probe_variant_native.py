"""Runtime probe of the native facade for every resolvable variant (NATIVE-ENVIRONMENT, plan section 15).

For each variant of ``config/variant_catalog.yaml`` the effective configuration is built with
``env.native_environment=true`` and handed to ``make_env`` with synthetic bars and features. The outcome
is recorded from the constructor itself, not from the static classification: ``refused`` with the named
features the facade raised, ``construction_failed`` with the exception type when the environment could not
be built for another reason, or ``constructed`` when no refusal was raised. The static table
``facade_classification.json`` must agree with the ``refused`` rows.

Run: ``python planning/native_modernization/probe_variant_native.py`` (writes ``variant_native_probe.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)

from configuration.configuration_loader import load_config
from market_data.loading.ticks import TickBook
from simulation.environment.trading_environment_factory import make_env
from training.configuration.variant_resolution import (
    DEFAULT_BASE,
    PROJECT_ROOT,
    load_experiments,
    resolve_effective_variant,
)

OUT = Path(__file__).resolve().parent / "variant_native_probe.json"
REFUSAL_PREFIX = "native_environment=True refuses this configuration"
# Resolution requires a VAE path when use_vae=1, but the environment never loads the VAE (the encoder is a
# learner-side observation transform), so the probe passes a placeholder that is never opened.
PROBE_VAE_PATH = "probe-only-vae-not-loaded.pth"


_FEATURE_FILL_ROUNDS = 200


def _missing_columns(message: str) -> list[str]:
    """Feature column names a construction error reports as missing, from its bracketed list."""
    if "missing" not in message.lower():
        return []
    start, end = message.find("["), message.find("]", message.find("["))
    if start < 0 or end < 0:
        return []
    return [
        part.strip().strip("'\"") for part in message[start + 1 : end].split(",") if part.strip()
    ]


def _probe_one(name: str) -> dict[str, Any]:
    try:
        effective = resolve_effective_variant(name, vae_path=PROBE_VAE_PATH)
    except Exception as exc:
        return {"variant": name, "outcome": "unresolved", "detail": type(exc).__name__, "named": []}
    overrides = [f"{key}={value}" for key, value in effective.design_overrides.items()]
    overrides.append("env.native_environment=true")
    base = str(effective.parameters.get("base_config", {}).get("path", DEFAULT_BASE))
    cfg = load_config(overrides, config_path=PROJECT_ROOT / base)
    bars = _make_deterministic_bars()
    features = _make_features(bars)
    # One quote per bar: enough for the tick-only precondition of make_env; the native check runs after it.
    ts_ns = bars.index.values.astype(np.int64)
    close = bars["close"].to_numpy(dtype=np.float64)
    tickbook = TickBook(ts_ns, close - 0.3, close + 0.3)
    algo = str(cfg.get("algorithm", "ppo"))
    reward = str(cfg.env.get("reward_mode", "dsr"))
    for _ in range(_FEATURE_FILL_ROUNDS):
        try:
            make_env(bars, features, cfg, algo=algo, reward=reward, tickbook=tickbook)
            break
        except ValueError as exc:
            missing = _missing_columns(str(exc))
            if not missing:
                return {
                    "variant": name,
                    "outcome": "construction_failed",
                    "detail": f"ValueError: {str(exc)[:160]}",
                    "named": [],
                }
            features = features.assign(**{column: 0.0 for column in missing})
        except NotImplementedError:
            break
        except Exception as exc:
            return {
                "variant": name,
                "outcome": "construction_failed",
                "detail": f"{type(exc).__name__}: {str(exc)[:160]}",
                "named": [],
            }
    try:
        make_env(bars, features, cfg, algo=algo, reward=reward, tickbook=tickbook)
    except NotImplementedError as exc:
        message = str(exc)
        named_text = message.split(": ", 1)[1] if ": " in message else ""
        named = [part.strip() for part in named_text.split(",") if part.strip()]
        return {"variant": name, "outcome": "refused", "detail": "", "named": named}
    except Exception as exc:
        return {
            "variant": name,
            "outcome": "construction_failed",
            "detail": f"{type(exc).__name__}: {str(exc)[:160]}",
            "named": [],
        }
    return {"variant": name, "outcome": "constructed", "detail": "", "named": []}


def build() -> dict[str, Any]:
    rows = [_probe_one(str(variant["name"])) for variant in load_experiments()["variants"]]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    return {"version": 1, "counts": counts, "variants": rows}


if __name__ == "__main__":
    table = build()
    OUT.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(table["counts"], sort_keys=True))
