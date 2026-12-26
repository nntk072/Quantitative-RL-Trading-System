"""Tests for the tabular decision provider."""

import numpy as np
import numpy.typing as npt
import pytest

from decisioning.adapters import TabularDecisionProvider
from decisioning.contracts import ActionSchemaRef, DecisionInput, DiscreteAction


class Classifier:
    classes_ = np.asarray(["sell", "buy"])

    def __init__(self, probabilities: npt.NDArray[np.float64] | None = None) -> None:
        self.probabilities = (
            probabilities if probabilities is not None else np.asarray([[0.2, 0.8]])
        )

    def predict_proba(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        assert values.shape == (1, 2)
        return self.probabilities


def build_provider(classifier: Classifier | None = None) -> TabularDecisionProvider:
    return TabularDecisionProvider(
        classifier or Classifier(),
        feature_names=("x", "y"),
        input_schema_version="obs-v1",
        action_schema=ActionSchemaRef("act-v1", "direction", ("hold", "buy", "sell"), "discrete"),
        provider_id="provider-1",
        model_id="model-1",
        class_to_action={"sell": "sell", "buy": "buy"},
    )


def test_tabular_provider_maps_argmax_class_to_action() -> None:
    result = build_provider().predict(DecisionInput({"x": 1.0, "y": 2.0}, "obs-v1"))
    assert result.action == DiscreteAction(index=1, name="buy")


def test_tabular_provider_rejects_classifier_without_classes() -> None:
    classifier = Classifier()
    classifier.classes_ = np.asarray([], dtype=str)

    with pytest.raises(ValueError, match="classifier classes must be non-empty"):
        TabularDecisionProvider(
            classifier,
            feature_names=("x", "y"),
            input_schema_version="obs-v1",
            action_schema=ActionSchemaRef("act-v1", "direction", ("hold",), "discrete"),
            provider_id="provider-1",
            model_id="model-1",
            class_to_action={},
        )


@pytest.mark.parametrize(
    "input_value",
    [
        DecisionInput({"x": 1.0, "y": 2.0}, "wrong"),
        DecisionInput({"y": 2.0, "x": 1.0}, "obs-v1"),
        DecisionInput({"x": 1.0}, "obs-v1"),
        DecisionInput({"x": [1.0], "y": 2.0}, "obs-v1"),  # type: ignore[dict-item]
        DecisionInput({"x": np.nan, "y": 2.0}, "obs-v1"),
    ],
)
def test_tabular_provider_rejects_invalid_input(input_value: DecisionInput) -> None:
    with pytest.raises(ValueError):
        build_provider().predict(input_value)


@pytest.mark.parametrize(
    "probabilities", [np.asarray([[0.2]]), np.asarray([[np.nan, 0.8]]), np.asarray([[0.2, 0.2]])]
)
def test_tabular_provider_rejects_malformed_probabilities(
    probabilities: npt.NDArray[np.float64],
) -> None:
    with pytest.raises(ValueError):
        build_provider(Classifier(probabilities)).predict(
            DecisionInput({"x": 1.0, "y": 2.0}, "obs-v1")
        )
