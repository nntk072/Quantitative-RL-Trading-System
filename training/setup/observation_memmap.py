"""Read-only observation-array materialization for vectorized environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.setup.environments import strategy_from_cfg


def publish_observation_memmap(
    features: pd.DataFrame,
    bars: pd.DataFrame,
    cfg: Any,
    path: Path,
) -> str | None:
    """Write the model-observation array to a file that workers can memory-map read-only.

    Single-environment runs keep the private ``to_numpy`` path. The pandas frame is still passed to the bundle builder;
    this removes only the extra float32 matrix copy per worker.

    Args:
        features: Feature frame of the observations.
        bars: Market bars aligned with ``features``.
        cfg: Run configuration.
        path: Destination file for the array.

    Returns:
        The path as a string when the array is written, otherwise ``None``.
    """
    if str(cfg.data.get("feature_cache_mode", "read_write")) == "memory_only":
        return None
    if int(cfg.env.get("n_envs", 1)) <= 1:
        return None
    strategy, _, _ = strategy_from_cfg(cfg)
    from simulation.environment.bundles import observation_features

    array, _ = observation_features(
        bars,
        features,
        strategy.raw_columns,
        reachable_r_validity_mask=bool(cfg.env.get("reachable_r_validity_mask", False)),
        exclude_trade_setup_candidates=bool(cfg.env.get("trade_setup_actions", False)),
        observation_feature_allowlist=cfg.env.get("observation_feature_allowlist"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return str(path)
