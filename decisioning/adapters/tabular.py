"""Adapt a fitted tabular classifier to the decision-provider contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from decisioning.contracts import (
    ActionSchemaRef,
    Decision,
    DecisionInput,
    DiscreteAction,
    PredictorMetadata,
)


class ProbabilisticClassifier(Protocol):
    """Describe a fitted classifier that exposes class probabilities."""

    classes_: npt.NDArray[Any]

    def predict_proba(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return class probabilities in the fitted class order.

        Args:
            values: Two-dimensional feature matrix with one column per fitted feature.

        Returns:
            Probability matrix with one column for each value in ``classes_``.
        """
        ...


class TabularDecisionProvider:
    """Decode fitted classifier probabilities into schema-validated discrete actions."""

    def __init__(
        self,
        classifier: ProbabilisticClassifier,
        *,
        feature_names: Sequence[str],
        input_schema_version: str,
        action_schema: ActionSchemaRef,
        provider_id: str,
        model_id: str,
        class_to_action: Mapping[Any, str],
    ) -> None:
        """Bind a fitted model to explicit input, class, and action semantics.

        Args:
            classifier: Fitted classifier exposing non-empty ``classes_`` and ``predict_proba``.
            feature_names: Required observation keys in the exact model-input order.
            input_schema_version: Observation schema version accepted by the classifier.
            action_schema: Versioned discrete action schema returned by this provider.
            provider_id: Stable identity recorded in provider metadata.
            model_id: Stable identity of the fitted classifier bundle.
            class_to_action: Exact mapping from fitted class labels to action names.

        Raises:
            ValueError: If identity, features, action schema, classifier classes, or mapping are
                empty, inconsistent, or invalid.
        """
        names = tuple(feature_names)
        classes = tuple(classifier.classes_)
        if not provider_id or not model_id or not input_schema_version:
            raise ValueError("provider, model, and input schema identities must be non-empty")
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("feature names must be non-empty and unique")
        if action_schema.kind != "discrete" or not action_schema.version or not action_schema.key:
            raise ValueError("tabular provider requires a versioned discrete action schema")
        if not action_schema.coordinates or len(set(action_schema.coordinates)) != len(
            action_schema.coordinates
        ):
            raise ValueError("action schema coordinates must be non-empty and unique")
        if not classes:
            raise ValueError("classifier classes must be non-empty")
        if len(set(classes)) != len(classes) or set(class_to_action) != set(classes):
            raise ValueError("class-to-action mapping must cover classifier classes exactly")
        if not set(class_to_action.values()).issubset(action_schema.coordinates):
            raise ValueError("class-to-action mapping must reference declared action coordinates")
        self._classifier = classifier
        self._model_id = model_id
        self._feature_names = names
        self._class_to_action = dict(class_to_action)
        self._metadata = PredictorMetadata(
            provider_id=provider_id,
            model_family=type(classifier).__name__,
            training_paradigm="supervised",
            input_schema_version=input_schema_version,
            action_schema=action_schema,
        )

    @property
    def metadata(self) -> PredictorMetadata:
        """Return the provider's declared inference contract.

        Returns:
            Provider identity, input schema version, and discrete action schema.
        """
        return self._metadata

    @property
    def model_id(self) -> str:
        """Return the identity of the fitted classifier bundle.

        Returns:
            Stable model identifier supplied at construction.
        """
        return self._model_id

    def predict(self, input: DecisionInput, *, deterministic: bool = True) -> Decision:
        """Return the action with the greatest predicted class probability.

        Args:
            input: Versioned observation whose keys and order match ``feature_names``.
            deterministic: Accepted for provider parity; this adapter always uses argmax.

        Returns:
            Decision carrying the provider's action schema and the mapped class action.

        Raises:
            ValueError: If input schema, features, or classifier probabilities are invalid or
                the classifier's class set changed after construction.
        """
        del deterministic
        if input.schema_version != self._metadata.input_schema_version:
            raise ValueError("observation schema differs from provider schema")
        if tuple(input.observation) != self._feature_names:
            raise ValueError("observation feature names or order differ from provider features")
        values: list[float] = []
        for name in self._feature_names:
            raw = np.asarray(input.observation[name])
            if raw.ndim != 0 or not np.issubdtype(raw.dtype, np.number):
                raise ValueError(f"feature {name!r} must be a numeric scalar")
            value = float(raw)
            if not np.isfinite(value):
                raise ValueError(f"feature {name!r} must be finite")
            values.append(value)
        probabilities = np.asarray(
            self._classifier.predict_proba(np.asarray([values], dtype=np.float64))
        )
        classes = tuple(self._classifier.classes_)
        if probabilities.shape != (1, len(classes)) or not np.issubdtype(
            probabilities.dtype, np.number
        ):
            raise ValueError("classifier probabilities have an invalid shape or type")
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1)
        ):
            raise ValueError(
                "classifier probabilities must be finite, non-negative, and sum to one"
            )
        if set(classes) != set(self._class_to_action):
            raise ValueError("classifier classes changed after provider construction")
        index = int(np.argmax(probabilities[0]))
        action_name = self._class_to_action[classes[index]]
        return Decision(
            action=DiscreteAction(
                index=self._metadata.action_schema.coordinates.index(action_name), name=action_name
            ),
            action_schema=self._metadata.action_schema,
        )


__all__ = ["ProbabilisticClassifier", "TabularDecisionProvider"]
