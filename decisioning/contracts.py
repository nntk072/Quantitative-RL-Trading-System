"""Stable inputs and outputs shared by decision-provider backends."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias

import numpy as np

ObservationValue: TypeAlias = np.ndarray[Any, Any] | float | int


@dataclass(frozen=True)
class ActionSchemaRef:
    """Names and version of the action layout used by a decision.

    Attributes:
        version: Action schema version.
        key: Stable identity key of the schema.
        coordinates: Category names (discrete) or coordinate names (continuous), in order.
        kind: ``"discrete"`` or ``"continuous"``.
    """

    version: str
    key: str
    coordinates: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class DecisionInput:
    """An observation plus its versioned semantic schema.

    Attributes:
        observation: Named observation arrays built from information available at the decision bar.
        schema_version: Observation schema version the values follow.
    """

    observation: Mapping[str, ObservationValue]
    schema_version: str


@dataclass(frozen=True)
class DiscreteAction:
    """A categorical choice with its stable category name.

    Attributes:
        index: Zero-based category index.
        name: Category name; must equal the schema coordinate at ``index``.
    """

    index: int
    name: str


@dataclass(frozen=True)
class ContinuousAction:
    """A scalar continuous action in the provider's declared action schema.

    Attributes:
        value: The scalar action value.
    """

    value: float


@dataclass(frozen=True)
class StructuredAction:
    """Named continuous coordinates from a versioned action schema.

    Attributes:
        coordinates: Value per schema coordinate name.
    """

    coordinates: Mapping[str, float]


DecisionAction: TypeAlias = DiscreteAction | ContinuousAction | StructuredAction


@dataclass(frozen=True)
class Decision:
    """A semantic action and the schema that defines its meaning.

    Attributes:
        action: The decoded action.
        action_schema: Schema that gives the action its meaning.
    """

    action: DecisionAction
    action_schema: ActionSchemaRef


@dataclass(frozen=True)
class PredictorMetadata:
    """Backend-neutral description of a provider's input and output.

    Attributes:
        provider_id: Identifier of the provider.
        model_family: Model class or family name.
        training_paradigm: How the model was trained, such as ``reinforcement_learning``.
        input_schema_version: Observation schema version accepted.
        action_schema: Action schema produced.
    """

    provider_id: str
    model_family: str
    training_paradigm: str
    input_schema_version: str
    action_schema: ActionSchemaRef


@dataclass(frozen=True)
class DecisionArtifactRef:
    """Stable identifier for a persisted provider or model bundle.

    Attributes:
        uri: Location of the bundle.
        format: Serialization format name.
        version: Optional bundle version.
    """

    uri: str
    format: str
    version: str | None = None


class DecisionProvider(Protocol):
    """Produces one schema-validated decision for each observation."""

    @property
    def metadata(self) -> PredictorMetadata:
        """Describe the input and output contract implemented by this provider.

        Returns:
            Provider id, input schema version, and action schema.
        """
        ...

    def predict(self, input: DecisionInput, *, deterministic: bool = True) -> Decision:
        """Produce an action for one versioned decision input.

        Args:
            input: Observation and schema identity to evaluate.
            deterministic: Select the deterministic policy action when supported.

        Returns:
            Versioned decision output compatible with the input contract.
        """
        ...


def to_policy_action(decision: Decision) -> int | np.ndarray[Any, Any]:
    """Convert a decision back to the action representation expected by Gym.

    Args:
        decision: Decision whose action must agree with its action schema.

    Returns:
        The integer category index for a discrete decision, otherwise a float32
        array ordered by the schema coordinates.

    Raises:
        ValueError: If the schema lacks a version, key, or coordinates, has
            duplicate coordinates, does not match the action type, or the
            action has an out-of-range index, a mismatched name or coordinate
            set, or non-finite values.
    """
    action = decision.action
    schema = decision.action_schema
    if not schema.version or not schema.key or not schema.coordinates:
        raise ValueError("decision action schema must have a version, key, and coordinates")
    if len(set(schema.coordinates)) != len(schema.coordinates):
        raise ValueError("decision action schema coordinates must be unique")
    if isinstance(action, DiscreteAction):
        if schema.kind != "discrete":
            raise ValueError("discrete decision requires a discrete action schema")
        if not isinstance(action.index, (int, np.integer)) or isinstance(action.index, bool):
            raise ValueError("discrete decision index must be an integer")
        if action.index < 0 or action.index >= len(schema.coordinates):
            raise ValueError("discrete decision index is outside its action schema")
        if action.name != schema.coordinates[action.index]:
            raise ValueError("discrete decision name disagrees with its action schema")
        return action.index
    if isinstance(action, ContinuousAction):
        if schema.kind != "continuous" or len(schema.coordinates) != 1:
            raise ValueError(
                "scalar continuous decision requires a one-coordinate continuous schema"
            )
        values = np.asarray([action.value], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("continuous decision must contain only finite values")
        return values
    if schema.kind != "continuous":
        raise ValueError("structured decision requires a continuous action schema")
    ordered = schema.coordinates
    if set(action.coordinates) != set(ordered):
        raise ValueError("structured decision coordinates disagree with its action schema")
    values = np.asarray([action.coordinates[name] for name in ordered], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("structured decision must contain only finite values")
    return values


__all__ = [
    "ActionSchemaRef",
    "ContinuousAction",
    "Decision",
    "DecisionArtifactRef",
    "DecisionInput",
    "DecisionProvider",
    "DiscreteAction",
    "PredictorMetadata",
    "StructuredAction",
    "to_policy_action",
]
