"""Stable decision-provider adapter for existing Stable-Baselines3 policies."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from decisioning.contracts import (
    ActionSchemaRef,
    ContinuousAction,
    Decision,
    DecisionInput,
    DiscreteAction,
    PredictorMetadata,
    StructuredAction,
)


class SB3DecisionProvider:
    """Wrap an SB3-compatible ``predict`` model without owning its lifecycle."""

    def __init__(
        self,
        model: Any,
        *,
        input_schema_version: str,
        provider_id: str = "sb3-policy",
    ) -> None:
        """Resolve the action schema from the model and build the metadata.

        Args:
            model: SB3-compatible model with ``predict`` and ``action_space``;
                a persisted ``_action_schema`` dict is required.
            input_schema_version: Observation schema version this provider accepts.
            provider_id: Identifier recorded in the metadata.

        Raises:
            ValueError: If the model lacks a persisted action schema or the
                schema is incomplete or has the wrong width.
            TypeError: If the action space is neither a one-dimensional
                ``Box`` nor ``Discrete``.
        """
        self._model = model
        self._input_schema_version = input_schema_version
        self._action_schema = self._resolve_action_schema(model)
        self._metadata = PredictorMetadata(
            provider_id=provider_id,
            model_family=type(model).__name__,
            training_paradigm="reinforcement_learning",
            input_schema_version=input_schema_version,
            action_schema=self._action_schema,
        )

    @property
    def metadata(self) -> PredictorMetadata:
        """Return the checkpoint identity and action schema resolved at setup.

        Returns:
            Metadata with the provider id, model class name, ``reinforcement_learning``
            paradigm, input schema version, and resolved action schema.
        """
        return self._metadata

    def predict(self, input: DecisionInput, *, deterministic: bool = True) -> Decision:
        """Predict and decode an SB3 action under the provider's schema contract.

        Args:
            input: Versioned observation and action-schema context.
            deterministic: Whether SB3 should select its deterministic action.

        Returns:
            A decision carrying the action schema resolved from the checkpoint.
            The model sees only ``input.observation``, built at the decision bar.

        Raises:
            ValueError: If the observation schema differs from the provider
                contract, or the model action does not fit the action schema.
        """
        if input.schema_version != self._input_schema_version:
            raise ValueError(
                f"observation schema {input.schema_version!r} differs from provider schema "
                f"{self._input_schema_version!r}"
            )
        action = self._model.predict(input.observation, deterministic=deterministic)[0]
        return Decision(
            action=self._decode_action(action),
            action_schema=self._action_schema,
        )

    def _decode_action(self, action: Any) -> DiscreteAction | ContinuousAction | StructuredAction:
        """Convert a raw SB3 action into a typed decision action.

        Args:
            action: Raw array-like action returned by ``model.predict``.

        Returns:
            A ``DiscreteAction`` for a discrete schema, a ``ContinuousAction``
            for a single-coordinate schema, else a ``StructuredAction`` keyed by
            coordinate name.

        Raises:
            ValueError: If a discrete action is not one finite in-range integer,
                or a continuous action has the wrong width or non-finite values.
        """
        if self._action_schema.kind == "discrete":
            values = np.asarray(action).reshape(-1)
            if values.size != 1:
                raise ValueError("SB3 discrete action must contain exactly one category")
            try:
                value = float(values[0])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("SB3 discrete action must be a finite integer") from exc
            if not np.isfinite(value) or not value.is_integer():
                raise ValueError("SB3 discrete action must be a finite integer")
            index = int(value)
            if index < 0 or index >= len(self._action_schema.coordinates):
                raise ValueError(f"SB3 discrete action {index} is outside the action schema")
            return DiscreteAction(index=index, name=self._action_schema.coordinates[index])

        values = np.asarray(action, dtype=np.float32).reshape(-1)
        names = self._action_schema.coordinates
        if values.size != len(names):
            raise ValueError(
                f"SB3 action width {values.size} differs from schema width {len(names)}"
            )
        if not np.isfinite(values).all():
            raise ValueError("SB3 continuous action must contain only finite values")
        if len(names) == 1:
            return ContinuousAction(value=float(values[0]))
        return StructuredAction(
            coordinates={name: float(value) for name, value in zip(names, values, strict=True)}
        )

    @staticmethod
    def _resolve_action_schema(model: Any) -> ActionSchemaRef:
        """Build the action schema reference from the model's space and saved schema.

        Args:
            model: SB3-compatible model with ``action_space`` and a persisted
                ``_action_schema`` dict (``kind``, ``coordinates``, ``version``, ``key``).

        Returns:
            Schema reference of kind ``discrete`` or ``continuous``.

        Raises:
            ValueError: If the persisted schema is missing, incomplete, or its
                coordinate count differs from the action space.
            TypeError: If the action space is neither a one-dimensional ``Box``
                nor ``Discrete``.
        """
        action_space = getattr(model, "action_space", None)
        saved = getattr(model, "_action_schema", None)
        if isinstance(action_space, spaces.Discrete):
            if isinstance(saved, dict) and saved.get("kind") == "discrete":
                names = tuple(str(name) for name in saved.get("coordinates", ()))
                version = str(saved.get("version", ""))
                key = str(saved.get("key", ""))
            else:
                raise ValueError("SB3 discrete model requires a persisted action schema")
            if len(names) != action_space.n or not version or not key:
                raise ValueError("SB3 discrete action schema is incomplete or has the wrong width")
            return ActionSchemaRef(version=version, key=key, coordinates=names, kind="discrete")

        shape = getattr(action_space, "shape", None)
        if not isinstance(action_space, spaces.Box) or shape is None or len(shape) != 1:
            raise TypeError("SB3 provider requires a one-dimensional Box or Discrete action space")
        if not isinstance(saved, dict):
            raise ValueError("SB3 continuous model requires a persisted action schema")
        names = tuple(str(name) for name in saved.get("coordinates", ()))
        version = str(saved.get("version", ""))
        key = str(saved.get("key", ""))
        if len(names) != int(shape[0]) or not version or not key:
            raise ValueError("SB3 continuous action schema is incomplete or has the wrong width")
        return ActionSchemaRef(version=version, key=key, coordinates=names, kind="continuous")


__all__ = ["SB3DecisionProvider"]
