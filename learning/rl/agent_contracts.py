"""Action and observation schema contracts for RL checkpoints and policies."""

from __future__ import annotations

from typing import Any

from gymnasium import spaces

from decisioning.actions import SCHEMA_VERSION, ActionSchema, DiscreteActionSchema
from decisioning.trade_setup import (
    TradeSetupActionSchema,
    validate_candidate_geometry_observation_schema,
    validate_trade_setup_observation_schema,
)
from learning.rl.ppo import _layout_key


def bind_discrete_action_schema(model: Any, schema: DiscreteActionSchema) -> None:
    """Record a categorical action schema on the SB3 model and its policy.

    Sets the version, layout key, and manifest attributes on ``model`` and, when present, on
    ``model.policy``. Both objects are modified in place.

    Args:
        model: SB3 model whose ``action_space`` must be a ``Discrete`` space.
        schema: Categorical schema whose width matches the action space.

    Raises:
        ValueError: If the action space is not ``Discrete`` or its size differs from
            ``schema.width``.
    """
    action_space = getattr(model, "action_space", None)
    if not isinstance(action_space, spaces.Discrete) or action_space.n != schema.width:
        raise ValueError("discrete action schema width differs from the model action space")
    manifest = schema.to_dict()
    model._action_schema_version = schema.version
    model._action_layout_key = schema.key
    model._action_schema = manifest
    policy = getattr(model, "policy", None)
    if policy is not None:
        policy._action_schema_version = schema.version
        policy._action_layout_key = schema.key
        policy._action_schema = manifest


def persist_action_schema(model: Any, env: Any) -> None:
    """Record the environment's action semantics on the SB3 model and its policy.

    A ``Box`` action space needs a declared ``ActionSchema`` or ``TradeSetupActionSchema`` on the
    environment. The one exception is a width-1 Box in directional mode (``strategy_actions``
    off), which is recorded with the legacy layout key and no manifest. A ``Discrete`` action space
    needs a declared ``DiscreteActionSchema``. Attributes are written in place on ``model`` and
    its policy.

    Args:
        model: SB3 model to annotate.
        env: Environment whose ``action_space`` and ``action_schema`` are read.

    Raises:
        ValueError: If a declared Box schema's width disagrees with the action space, a Box action
            space has no declared schema and is not the width-1 directional case, or a Discrete
            action space has no ``DiscreteActionSchema``.
    """
    action_space = env.action_space
    policy = getattr(model, "policy", None)
    if isinstance(action_space, spaces.Box):
        width = int(action_space.shape[0])
        schema = getattr(env, "action_schema", None)
        if isinstance(schema, (ActionSchema, TradeSetupActionSchema)):
            if width != schema.width:
                raise ValueError(
                    f"action space width {width} disagrees with declared schema width "
                    f"{schema.width}"
                )
            layout_key = schema.key
            schema_manifest = schema.to_dict()
        elif width == 1 and not bool(getattr(env, "strategy_actions", False)):
            # A width-1 Box is the continuous directional mode, not the overlay schema.
            layout_key = _layout_key(width)
            schema_manifest = None
        else:
            raise ValueError(
                "Box strategy actions require a declarative ActionSchema; "
                "action width alone cannot identify coordinate meanings"
            )

        model._action_layout_key = layout_key
        schema_version = schema.version if schema is not None else SCHEMA_VERSION
        model._action_schema_version = schema_version
        if policy is not None:
            policy._action_layout_key = layout_key
            policy._action_schema_version = schema_version
        if schema_manifest is not None:
            model._action_schema = schema_manifest
            if policy is not None:
                policy._action_schema = schema_manifest
    elif isinstance(action_space, spaces.Discrete):
        schema = getattr(env, "action_schema", None)
        if not isinstance(schema, DiscreteActionSchema):
            raise ValueError(
                "discrete trading actions require a declared categorical action schema"
            )
        bind_discrete_action_schema(model, schema)


def validate_model_action_schema(
    model: Any,
    expected_schema: ActionSchema | TradeSetupActionSchema,
    *,
    allow_legacy: bool = False,
    legacy_layout_key: str | None = None,
) -> str | None:
    """Validate a loaded checkpoint's Box action semantics against the run's schema.

    SB3 reconstructs the policy when loading, so its constructor default key
    cannot prove the saved layout. Versioned metadata belongs on the PPO model
    (included in SB3's serialized model data). Unversioned checkpoints require
    an explicit legacy opt-in plus an explicit layout selection. Width alone
    cannot distinguish layouts such as ``6_dir`` and ``6_sl``. The one
    supported width migration is the documented 4D no-exit layout to the
    current 5D base layout, with a structural-exit coordinate appended at
    inference time.

    On success the validated manifest is written to ``model`` and its policy. A versioned
    checkpoint has its layout key restored to the policy, which SB3 rebuilt with a default.

    Args:
        model: Loaded SB3 model to validate. Its metadata attributes are updated in place.
        expected_schema: Schema required by the run.
        allow_legacy: Permit an unversioned checkpoint. Only True enables the legacy path.
        legacy_layout_key: Layout the unversioned checkpoint is declared to use. Required on the
            legacy path. ``legacy4_no_exit_v1`` selects the one supported width migration.

    Returns:
        ``"legacy4_no_exit_v1_to_overlay-action-v2-5"`` when the 4D legacy checkpoint is
        migrated, otherwise None.

    Raises:
        ValueError: If an unversioned checkpoint lacks the legacy opt-in or layout key, the legacy
            layout or width disagrees with the run, a trade-setup schema is required but
            unversioned metadata was supplied, or a versioned checkpoint's width, version, or
            layout differs from the expected schema.
    """
    shape = getattr(getattr(model, "action_space", None), "shape", None)
    actual_width = int(shape[0]) if shape and len(shape) == 1 else None
    policy = getattr(model, "policy", None)
    version = getattr(model, "_action_schema_version", None)
    layout = getattr(model, "_action_layout_key", None)
    # Fall back to policy metadata for lightweight adapters. An unversioned SB3 policy carries no
    # version, so its default key never proves the layout.
    if version is None:
        version = getattr(policy, "_action_schema_version", None)
        if version is not None and layout is None:
            layout = getattr(policy, "_action_layout_key", None)

    if version is None:
        if not allow_legacy:
            raise ValueError("unversioned action checkpoint needs explicit legacy opt-in")
        if legacy_layout_key is None:
            raise ValueError("unversioned action checkpoint needs an explicit legacy layout key")
        if layout is not None and layout != expected_schema.key:
            raise ValueError(
                f"legacy action layout {layout!r} differs from {expected_schema.key!r}"
            )
        migration: str | None = None
        if isinstance(expected_schema, TradeSetupActionSchema):
            raise ValueError("trade-setup action checkpoints require versioned schema metadata")
        if legacy_layout_key == "legacy4_no_exit_v1":
            if actual_width != 4 or expected_schema.key != "5":
                raise ValueError(
                    "legacy4_no_exit_v1 requires a 4D checkpoint and the current 5D base layout"
                )
            migration = "legacy4_no_exit_v1_to_overlay-action-v2-5"
        elif legacy_layout_key != expected_schema.key:
            raise ValueError(
                f"explicit legacy layout {legacy_layout_key!r} differs from "
                f"expected {expected_schema.key!r}"
            )
        elif actual_width != expected_schema.width:
            raise ValueError(
                f"legacy action width {actual_width} disagrees with "
                f"selected layout {legacy_layout_key!r} width {expected_schema.width}"
            )
        manifest = expected_schema.to_dict()
        manifest["checkpoint_metadata"] = "legacy_unversioned"
        manifest["legacy_layout_key"] = legacy_layout_key
        manifest["migration"] = migration
        model._action_schema = manifest
        if policy is not None:
            policy._action_schema = manifest
        return migration

    if actual_width != expected_schema.width:
        raise ValueError(
            f"checkpoint action width {actual_width} disagrees with "
            f"expected width {expected_schema.width}"
        )

    if version != expected_schema.version:
        raise ValueError(
            f"action schema version {version!r} differs from {expected_schema.version!r}"
        )
    if layout != expected_schema.key:
        raise ValueError(f"action layout {layout!r} differs from {expected_schema.key!r}")
    # SB3 rebuilt the policy with a constructor default. Restore the validated layout so mode-prior
    # coordinates are correct after loading.
    if policy is not None:
        policy._action_layout_key = layout
        policy._action_schema_version = version
    # The manifest is metadata for dashboards and exports and does not change the policy's action
    # coordinates.
    manifest = expected_schema.to_dict()
    manifest["checkpoint_metadata"] = "versioned"
    model._action_schema = manifest
    if policy is not None:
        policy._action_schema = manifest
    return None


def validate_model_discrete_action_schema(
    model: Any,
    expected_schema: DiscreteActionSchema,
    source_schema: dict[str, Any] | None,
    *,
    allow_legacy: bool = False,
    legacy_layout_key: str | None = None,
) -> str:
    """Validate a loaded checkpoint's ordered categorical action meaning against the run's schema.

    Checks the action count, then the source run manifest, then the checkpoint's own metadata.
    A checkpoint without metadata, or a manifest that is missing, is accepted only on the
    explicit legacy path, which requires the exact layout key. On success the manifest is
    written to ``model`` and its policy, and the schema is bound with ``bind_discrete_action_schema``.

    Args:
        model: Loaded SB3 model with a ``Discrete`` action space. Modified in place.
        expected_schema: Categorical schema required by the run.
        source_schema: Schema recorded in the source run manifest, or None when the manifest has
            none.
        allow_legacy: Permit legacy checkpoints. Only True enables the legacy path.
        legacy_layout_key: Exact layout key that the legacy path requires.

    Returns:
        ``"verified"`` when the source manifest matches the run schema, or
        ``"legacy_unverified"`` when the legacy path was taken.

    Raises:
        ValueError: If the action space is not ``Discrete`` or its size differs from the run's
            schema. Also raised when the source manifest is missing without the legacy opt-in or
            the exact layout key, when the manifest differs from the run config, when an
            unversioned checkpoint lacks the legacy opt-in or layout key, or when the checkpoint's
            version, layout key, or manifest differs from the run config.
    """
    action_space = getattr(model, "action_space", None)
    if not isinstance(action_space, spaces.Discrete) or action_space.n != expected_schema.width:
        actual_n = getattr(action_space, "n", None)
        raise ValueError(
            "checkpoint discrete action count disagrees with the run schema: "
            f"checkpoint={actual_n}, expected={expected_schema.width}"
        )

    expected = expected_schema.to_dict()
    if source_schema is None:
        if not allow_legacy or legacy_layout_key != expected_schema.key:
            raise ValueError(
                "source run manifest lacks the discrete action schema; explicit legacy opt-in "
                "and the exact discrete layout key are required"
            )
        disposition = "legacy_unverified"
    elif source_schema != expected:
        raise ValueError("source run manifest discrete action schema differs from the run config")
    else:
        disposition = "verified"

    version = getattr(model, "_action_schema_version", None)
    layout_key = getattr(model, "_action_layout_key", None)
    checkpoint_schema = getattr(model, "_action_schema", None)
    policy = getattr(model, "policy", None)
    if version is None and checkpoint_schema is None:
        if not allow_legacy or legacy_layout_key != expected_schema.key:
            raise ValueError(
                "unversioned discrete action checkpoint needs explicit legacy opt-in "
                "and the exact discrete layout key"
            )
        disposition = "legacy_unverified"
    elif (
        version != expected_schema.version
        or layout_key != expected_schema.key
        or checkpoint_schema != expected
    ):
        raise ValueError("checkpoint discrete action schema differs from the run config")

    manifest = dict(expected)
    manifest["checkpoint_metadata"] = (
        "versioned" if disposition == "verified" else "legacy_unverified"
    )
    bind_discrete_action_schema(model, expected_schema)
    model._action_schema = manifest
    if policy is not None:
        policy._action_schema = manifest
    return disposition


def validate_model_observation_schema(
    model: Any,
    expected_schema: Any,
    *,
    allow_legacy_v1: bool = False,
) -> None:
    """Reject a checkpoint whose account-state coordinate meanings differ from the expected schema.

    The expected schema's dict form is written to ``model._observation_schema`` on success.

    Args:
        model: Loaded SB3 model. Its ``_observation_schema`` is read and then replaced in place.
        expected_schema: Observation schema required by the run. Must provide ``to_dict()``.
        allow_legacy_v1: Permit the legacy v1 observation schema. Only True enables that path.

    Raises:
        Exception: Whatever ``validate_observation_schema`` raises when the stored schema does not
            match the expected one.
    """
    from decisioning.observations import validate_observation_schema

    actual = getattr(model, "_observation_schema", None)
    validate_observation_schema(actual, expected_schema, allow_legacy_v1=allow_legacy_v1)
    model._observation_schema = expected_schema.to_dict()


def validate_model_trade_setup_observation_schema(
    model: Any, expected_schema: dict[str, Any] | None
) -> None:
    """Validate the checkpoint's stored trade-setup mask metadata.

    Args:
        model: Loaded SB3 model carrying ``_trade_setup_observation_schema``.
        expected_schema: Trade-setup mask schema required by the configured environment, or None.

    Raises:
        Exception: Whatever ``validate_trade_setup_observation_schema`` raises on a mismatch.
    """
    actual = getattr(model, "_trade_setup_observation_schema", None)
    validate_trade_setup_observation_schema(actual, expected_schema)


def validate_model_candidate_geometry_observation_schema(
    model: Any, expected_schema: dict[str, Any] | None
) -> None:
    """Validate the checkpoint's stored candidate-geometry observation metadata.

    Args:
        model: Loaded model carrying the persisted candidate schema.
        expected_schema: Candidate schema required by the configured environment, or None.

    Raises:
        Exception: Whatever ``validate_candidate_geometry_observation_schema`` raises on a
            mismatch.
    """
    actual = getattr(model, "_candidate_geometry_observation_schema", None)
    validate_candidate_geometry_observation_schema(actual, expected_schema)


__all__ = [
    "bind_discrete_action_schema",
    "persist_action_schema",
    "validate_model_action_schema",
    "validate_model_candidate_geometry_observation_schema",
    "validate_model_discrete_action_schema",
    "validate_model_observation_schema",
    "validate_model_trade_setup_observation_schema",
]
