"""The training and evaluation environments differ only in their declared episode protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)

# Attributes that may differ by design: how episodes start, end and reset, the training-only
# trailing kill switches. The entry cap is not listed: evaluation always applies it, so training must too.
ALLOWED_DIFFERENCES = {
    "episodic",
    "evaluation",
    "max_episode_steps",
    "reset_start_mode",
    "_uncapped_sessions",
}


def _scalar_attributes(env: Any) -> dict[str, Any]:
    """Return the plain-value attributes that define an environment's behaviour.

    Args:
        env: Environment whose attributes are read.

    Returns:
        Mapping of attribute name to value for numbers, strings, booleans, None and tuples of them.
    """
    out: dict[str, Any] = {}
    for name, value in vars(env).items():
        if (
            isinstance(value, (bool, int, float, str, type(None)))
            or isinstance(value, tuple)
            and all(isinstance(v, (bool, int, float, str)) for v in value)
        ):
            out[name] = value
    return out


def test_training_and_evaluation_envs_share_every_rule_except_the_episode_protocol(
    tmp_path: Path,
) -> None:
    """Entry cap, cooldown, blackout, costs, latency, sizing and masks are the same in both."""
    from configuration import load_config
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.spec import EnvSpec
    from simulation.environment.worker import make_bundle_env
    from trading.strategies import BaselineStrategy

    bars = _make_deterministic_bars(n=96)
    features = _make_features(bars)
    cfg = load_config()
    cfg.env.max_entries_per_session = 3
    cfg.env.entry_cooldown_bars = 15
    cfg.env.open_manipulation_bars = 10
    cfg.env.uncapped_session_fraction = 0.0
    bundle_path = build_env_bundle(
        tmp_path,
        bars,
        features,
        cfg,
        raw_columns=list(BaselineStrategy().raw_columns),
        feature_config_hash="train-eval-parity-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )

    def build(**kwargs: Any) -> Any:
        return make_bundle_env(
            EnvSpec.from_cfg(
                cfg, algo="ppo", reward="dsr", arch="tcn", bundle_dir=str(bundle_path), **kwargs
            )
        )

    training = _scalar_attributes(build())
    evaluation = _scalar_attributes(build(episodic=False, evaluation=True))
    sampled = _scalar_attributes(build(episodic=True, evaluation=True, sampled_starts=True))

    def drift(left: dict[str, Any], right: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
        names = (set(left) | set(right)) - ALLOWED_DIFFERENCES
        return {
            name: (left.get(name), right.get(name))
            for name in sorted(names)
            if not _equal(left.get(name), right.get(name))
        }

    assert drift(training, evaluation) == {}
    assert drift(training, sampled) == {}
    assert training["max_entries_per_session"] == evaluation["max_entries_per_session"] == 3


def _equal(left: Any, right: Any) -> bool:
    """Return whether two attribute values match, treating NaN as equal to NaN.

    Args:
        left: First value.
        right: Second value.

    Returns:
        True when the values are equal.
    """
    if isinstance(left, float) and isinstance(right, float):
        return bool(np.isclose(left, right, equal_nan=True))
    return bool(left == right)
