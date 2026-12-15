"""Small Torch classifier that exercises the non-RL learner and decision-provider path.

This backend is an architectural reference for supervised predictors. It has
no Gymnasium, simulator, or Stable-Baselines3 dependency. Production supervised
experiments should provide their own data preparation and model configuration.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from artifacts.contracts import ArtifactRef
from decisioning.actions import build_discrete_trading_action_schema
from decisioning.contracts import (
    ActionSchemaRef,
    Decision,
    DecisionInput,
    DiscreteAction,
    PredictorMetadata,
)
from learning.contracts import FitRequest, FitResult, Learner


class _ReferenceClassifier(nn.Module):
    """Linear-Tanh-Linear MLP over the flattened sequence concatenated with the account vector."""

    def __init__(self, sequence_shape: tuple[int, int], account_width: int, n_actions: int) -> None:
        """Build the 32-unit hidden layer and the output layer over the class scores.

        Args:
            sequence_shape: ``(time, features)`` of each sequence. Flattened into the input.
            account_width: Width of the account vector.
            n_actions: Number of output classes.
        """
        super().__init__()
        input_width = sequence_shape[0] * sequence_shape[1] + account_width
        self.network = nn.Sequential(
            nn.Linear(input_width, 32),
            nn.Tanh(),
            nn.Linear(32, n_actions),
        )

    def forward(self, sequence: torch.Tensor, account: torch.Tensor) -> torch.Tensor:
        """Score each class from the flattened sequence and the account vector.

        Args:
            sequence: Batched window with shape ``[batch, time, features]``.
            account: Batched account vector with shape ``[batch, account_width]``.

        Returns:
            Unnormalized class scores (logits) with shape ``[batch, n_actions]``.
        """
        batch = sequence.shape[0]
        flattened = sequence.reshape(batch, -1)
        return cast(torch.Tensor, self.network(torch.cat((flattened, account), dim=1)))


def _action_schema_ref() -> ActionSchemaRef:
    """Return the discrete trading action schema as an ``ActionSchemaRef``.

    Returns:
        Reference built from ``build_discrete_trading_action_schema``.
    """
    schema = build_discrete_trading_action_schema()
    return ActionSchemaRef(
        version=schema.version,
        key=schema.key,
        coordinates=schema.names,
        kind="discrete",
    )


class ReferenceTorchProvider:
    """Wrap a fitted Torch classifier as a backend-neutral decision provider."""

    def __init__(
        self,
        model: nn.Module,
        *,
        input_schema_version: str,
        action_schema: ActionSchemaRef | None = None,
    ) -> None:
        """Put the model in eval mode and record the provider metadata.

        Args:
            model: Fitted classifier. It is switched to eval mode in place.
            input_schema_version: Version of the observation schema this provider accepts.
            action_schema: Action schema to report. Defaults to the discrete trading schema.
        """
        self.model = model.eval()
        self._metadata = PredictorMetadata(
            provider_id="reference-torch-supervised",
            model_family="torch_mlp_classifier",
            training_paradigm="supervised",
            input_schema_version=input_schema_version,
            action_schema=action_schema or _action_schema_ref(),
        )

    @property
    def metadata(self) -> PredictorMetadata:
        """Return the schema and provenance metadata for the wrapped model.

        Returns:
            ``PredictorMetadata`` naming the provider, model family, input schema version, and action schema.
        """
        return self._metadata

    def predict(self, input: DecisionInput, *, deterministic: bool = True) -> Decision:
        """Predict one action from a versioned observation.

        The action is the argmax class. ``deterministic`` is accepted for interface compatibility
        and has no effect.

        Args:
            input: Versioned observation and schema identity. Its ``observation`` must hold a
                ``seq`` ``[time, features]`` array and an ``account`` vector.
            deterministic: Accepted for interface compatibility. Has no effect.

        Returns:
            ``Decision`` whose action is the argmax class, with the provider's action schema.

        Raises:
            ValueError: If the input schema version does not match the fitted predictor, the
                observation shapes are not one sequence and one account vector, or the argmax
                index is outside the declared action schema.
        """
        del deterministic
        if input.schema_version != self.metadata.input_schema_version:
            raise ValueError("decision input schema does not match the fitted predictor")
        sequence = np.asarray(input.observation["seq"], dtype=np.float32)
        account = np.asarray(input.observation["account"], dtype=np.float32)
        if sequence.ndim != 2 or account.ndim != 1:
            raise ValueError("reference classifier expects one sequence and one account vector")
        with torch.inference_mode():
            logits = self.model(
                torch.from_numpy(sequence[None, ...]),
                torch.from_numpy(account[None, ...]),
            )
            index = int(torch.argmax(logits, dim=1).item())
        schema = self.metadata.action_schema
        if index >= len(schema.coordinates):
            raise ValueError("classifier output is outside its declared action schema")
        return Decision(
            action=DiscreteAction(index=index, name=schema.coordinates[index]),
            action_schema=schema,
        )


class ReferenceTorchLearner(Learner):
    """Fit a small categorical classifier and persist a self-describing artifact."""

    def __init__(
        self,
        observations: Mapping[str, np.ndarray[Any, Any]],
        labels: np.ndarray[Any, Any],
        *,
        checkpoint_path: str | Path,
        learning_rate: float = 1e-2,
    ) -> None:
        """Store the training arrays, the checkpoint path, and the learning rate.

        No provider exists until ``fit`` runs.

        Args:
            observations: Mapping with ``seq`` ``[N, T, F]`` and ``account`` ``[N, A]`` arrays.
            labels: Integer class index for each observation, shape ``[N]``.
            checkpoint_path: File that ``fit`` writes the artifact to.
            learning_rate: Adam learning rate.
        """
        self.observations = observations
        self.labels = labels
        self.checkpoint_path = Path(checkpoint_path)
        self.learning_rate = learning_rate
        self.provider: ReferenceTorchProvider | None = None

    def fit(self, request: FitRequest) -> FitResult:
        """Train with full-batch Adam for ``requested_steps`` steps, then save the classifier.

        ``request.seed`` seeds torch's global RNG before the model is built. The artifact is a
        dict holding the model family, schema identities, sequence shape, account width, and
        ``state_dict``. ``self.provider`` is set to a provider wrapping the trained model.

        Args:
            request: Fit request. ``seed`` seeds torch, and ``requested_steps`` is the number of
                full-batch optimizer steps.

        Returns:
            FitResult whose artifact is the saved file, with its SHA-256 digest. Its
            ``training_steps`` equals ``requested_steps``, not a cumulative count.

        Raises:
            ValueError: If the observation arrays are not aligned ``[N, T, F]`` and ``[N, A]``,
                the labels do not hold one class per observation, a label is outside the declared
                action schema, or any observation is not finite.
        """
        sequence = np.asarray(self.observations.get("seq"), dtype=np.float32)
        account = np.asarray(self.observations.get("account"), dtype=np.float32)
        labels = np.asarray(self.labels, dtype=np.int64)
        if sequence.ndim != 3 or account.ndim != 2 or len(sequence) != len(account):
            raise ValueError("training observations must have aligned [N,T,F] and [N,A] arrays")
        if labels.shape != (len(sequence),) or len(labels) == 0:
            raise ValueError("training labels must have one class for each observation")
        action_schema = _action_schema_ref()
        if np.any(labels < 0) or np.any(labels >= len(action_schema.coordinates)):
            raise ValueError("training labels must belong to the declared action schema")
        if not np.isfinite(sequence).all() or not np.isfinite(account).all():
            raise ValueError("training observations must be finite")

        torch.manual_seed(request.seed)
        sequence_shape = (int(sequence.shape[1]), int(sequence.shape[2]))
        model = _ReferenceClassifier(
            sequence_shape, account.shape[1], len(action_schema.coordinates)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        x_sequence = torch.from_numpy(sequence)
        x_account = torch.from_numpy(account)
        y = torch.from_numpy(labels)
        model.train()
        for _ in range(request.requested_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x_sequence, x_account), y)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_family": "torch_mlp_classifier",
                "training_paradigm": "supervised",
                "input_schema_version": request.input_schema_version,
                "dataset_id": request.dataset.dataset_id,
                "config_identity": request.config_identity,
                "seed": request.seed,
                "action_schema": {
                    "version": action_schema.version,
                    "key": action_schema.key,
                    "coordinates": action_schema.coordinates,
                    "kind": action_schema.kind,
                },
                "sequence_shape": tuple(sequence.shape[1:]),
                "account_width": int(account.shape[1]),
                "state_dict": model.state_dict(),
            },
            self.checkpoint_path,
        )
        digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        self.provider = ReferenceTorchProvider(
            model,
            input_schema_version=request.input_schema_version,
            action_schema=action_schema,
        )
        return FitResult(
            artifact=ArtifactRef(
                key=f"model:{self.checkpoint_path.name}",
                media_type="application/x-pytorch-state-dict",
                sha256=digest,
            ),
            dataset=request.dataset,
            config_identity=request.config_identity,
            input_schema_version=request.input_schema_version,
            requested_steps=request.requested_steps,
            training_steps=request.requested_steps,
        )


def load_reference_torch_provider(path: str | Path) -> ReferenceTorchProvider:
    """Load a reference artifact and validate its declared schemas before use.

    Args:
        path: Artifact written by ``ReferenceTorchLearner.fit``. It is loaded with ``weights_only=True``.

    Returns:
        ``ReferenceTorchProvider`` wrapping the restored classifier.

    Raises:
        ValueError: If the payload is not a mapping, its model family or paradigm is not the
            reference classifier, its metadata is incomplete or invalid, or its action schema is
            empty, has no version or key, or is not discrete.
        RuntimeError: If the stored ``state_dict`` does not match the declared shapes, as raised
            by ``load_state_dict``.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("reference classifier artifact must contain a mapping")
    if payload.get("model_family") != "torch_mlp_classifier":
        raise ValueError("unsupported reference classifier model family")
    if payload.get("training_paradigm") != "supervised":
        raise ValueError("reference classifier artifact is not supervised")
    input_schema_version = payload.get("input_schema_version")
    sequence_shape = payload.get("sequence_shape")
    account_width = payload.get("account_width")
    action_data = payload.get("action_schema")
    state_dict = payload.get("state_dict")
    if (
        not isinstance(input_schema_version, str)
        or not isinstance(sequence_shape, (tuple, list))
        or len(sequence_shape) != 2
        or not all(isinstance(value, int) and value > 0 for value in sequence_shape)
        or not isinstance(account_width, int)
        or account_width <= 0
        or not isinstance(action_data, dict)
        or not isinstance(action_data.get("coordinates"), (tuple, list))
        or not all(isinstance(value, str) for value in action_data["coordinates"])
        or not isinstance(state_dict, dict)
    ):
        raise ValueError("reference classifier artifact metadata is incomplete")
    coordinates = tuple(action_data["coordinates"])
    if not coordinates:
        raise ValueError("reference classifier action schema is empty")
    action_schema = ActionSchemaRef(
        version=str(action_data.get("version", "")),
        key=str(action_data.get("key", "")),
        coordinates=coordinates,
        kind=str(action_data.get("kind", "")),
    )
    if not action_schema.version or not action_schema.key or action_schema.kind != "discrete":
        raise ValueError("reference classifier action schema is invalid")
    model = _ReferenceClassifier(
        (int(sequence_shape[0]), int(sequence_shape[1])), account_width, len(coordinates)
    )
    model.load_state_dict(state_dict)
    return ReferenceTorchProvider(
        model,
        input_schema_version=input_schema_version,
        action_schema=action_schema,
    )


def build_reference_torch_learner(
    observations: Mapping[str, np.ndarray[Any, Any]],
    labels: np.ndarray[Any, Any],
    *,
    checkpoint_path: str | Path,
    learning_rate: float = 1e-2,
) -> Learner:
    """Return a ``ReferenceTorchLearner`` for the given arrays.

    Args:
        observations: Mapping with ``seq`` ``[N, T, F]`` and ``account`` ``[N, A]`` arrays.
        labels: Integer class index for each observation, shape ``[N]``.
        checkpoint_path: File that ``fit`` writes the artifact to.
        learning_rate: Adam learning rate.

    Returns:
        ``ReferenceTorchLearner`` that implements the ``Learner`` protocol.
    """
    return ReferenceTorchLearner(
        observations,
        labels,
        checkpoint_path=checkpoint_path,
        learning_rate=learning_rate,
    )


__all__ = [
    "ReferenceTorchLearner",
    "ReferenceTorchProvider",
    "build_reference_torch_learner",
    "load_reference_torch_provider",
]
