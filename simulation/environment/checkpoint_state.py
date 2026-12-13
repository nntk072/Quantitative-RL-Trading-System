"""Runtime snapshot support for deterministic environment continuation."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

ENVIRONMENT_STATE_SCHEMA = "trading-env-runtime-v1"


class EnvironmentCheckpointStateMixin:
    """Capture mutable runtime state while reusing the prepared market data."""

    def checkpoint_state(self) -> dict[str, Any]:
        """Return a detached snapshot of the environment state needed to continue stepping.

        Market frames, derived arrays, memory maps, bundle arrays and derived caches are rebuilt
        from the registered run inputs and are deliberately excluded. Every other instance field is
        deep-copied.

        Returns:
            Dict with the state ``schema``, the environment class path and a ``runtime`` mapping.

        Raises:
            TypeError: If a runtime field cannot be deep-copied.
        """
        runtime: dict[str, Any] = {}
        for key, value in vars(self).items():
            if self._is_checkpoint_static(key, value):
                continue
            try:
                runtime[key] = copy.deepcopy(value)
            except Exception as exc:
                raise TypeError(f"environment runtime field cannot be checkpointed: {key}") from exc
        return {
            "schema": ENVIRONMENT_STATE_SCHEMA,
            "environment": f"{type(self).__module__}.{type(self).__qualname__}",
            "runtime": runtime,
        }

    def restore_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot into an identically configured, freshly constructed environment.

        Sets each saved field on ``self`` from a deep copy and clears derived caches.

        Args:
            state: Snapshot produced by :meth:`checkpoint_state`.

        Raises:
            ValueError: If the schema is unsupported, the snapshot belongs to another environment
                class, there is no ``runtime`` mapping, or it contains a reserved (static) field.
        """
        if state.get("schema") != ENVIRONMENT_STATE_SCHEMA:
            raise ValueError("unsupported environment checkpoint state schema")
        environment = f"{type(self).__module__}.{type(self).__qualname__}"
        if state.get("environment") != environment:
            raise ValueError("environment checkpoint state belongs to another environment type")
        runtime = state.get("runtime")
        if not isinstance(runtime, Mapping):
            raise ValueError("environment checkpoint state has no runtime mapping")
        for key, value in runtime.items():
            if not isinstance(key, str) or self._is_checkpoint_static(key, None):
                raise ValueError("environment checkpoint state contains a reserved field")
            setattr(self, key, copy.deepcopy(value))
        self._clear_derived_checkpoint_caches()

    @staticmethod
    def _is_checkpoint_static(key: str, value: Any) -> bool:
        """Return whether a field is data-heavy immutable input or a disposable derived cache.

        Args:
            key: Instance attribute name.
            value: Attribute value.

        Returns:
            ``True`` for names containing ``cache``, the registered input names, and NumPy or
            pandas array-like values; these are excluded from checkpoints.
        """
        if "cache" in key.lower():
            return True
        if key in {
            "bars",
            "features",
            "pre_ny_data",
            "pre_ny_by_date",
            "_bundle_arrays",
            "_tickbook",
            "_obs_features_mmap",
            "_news_block_mask",
            "vae",
        }:
            return True
        return isinstance(value, (np.ndarray, pd.DataFrame, pd.Series, pd.Index))

    def _clear_derived_checkpoint_caches(self) -> None:
        """Drop caches that refer to market arrays or pre-restore observations."""
        for key, value in tuple(vars(self).items()):
            if "cache" not in key.lower():
                continue
            setattr(self, key, {} if isinstance(value, dict) else None)
