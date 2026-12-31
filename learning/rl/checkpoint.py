"""Load, resume, and validate SB3 checkpoints, including the archived legacy layouts."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.save_util import json_to_data

from artifacts.checkpoint_resume import validate_checkpoint_receipt
from learning.rl.checkpoint_runtime import (
    load_training_runtime,
    restore_training_runtime,
    training_runtime_path,
)


def _install_pre_reorganization_checkpoint_modules() -> None:
    """Register legacy module names so checkpoints saved before the package move can be unpickled.

    Creates empty ``quant_rl`` and ``quant_rl.models`` package stubs in ``sys.modules`` when they
    are absent, then points three archived class-module names at their current modules. This
    mutates ``sys.modules`` for the whole process.
    """
    import importlib
    import sys
    from types import ModuleType

    legacy_packages = ("quant_rl", "quant_rl.models")
    for name in legacy_packages:
        module = sys.modules.get(name)
        if module is None:
            module = ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        parent_name, _, attribute = name.rpartition(".")
        if parent_name:
            setattr(sys.modules[parent_name], attribute, module)

    moved_modules = {
        "quant_rl.models.encoder": "models.encoders.tcn",
        "quant_rl.models.ppo_policy": "learning.rl.ppo",
        "quant_rl.models.rollout_buffer": "learning.rl.rollout_buffer",
    }
    for legacy_name, current_name in moved_modules.items():
        module = importlib.import_module(current_name)
        sys.modules[legacy_name] = module
        parent_name, _, attribute = legacy_name.rpartition(".")
        setattr(sys.modules[parent_name], attribute, module)


def load_sb3_checkpoint(
    path: Path,
    *,
    legacy_layout_key: str | None = None,
    device: Any = "auto",
    algo: str = "ppo",
) -> Any:
    """Load an SB3 checkpoint, applying the archived migration only when its layout key is given.

    Any ``legacy_layout_key`` other than ``legacy4_no_exit_v1`` is ignored and the checkpoint loads
    through SB3 directly. The ``legacy4_no_exit_v1`` migration reads a 4-D PPO checkpoint from the
    archived TCN family. It swaps in ``LegacyTCNEncoderV1`` and ``LegacyClampedStdMultiInputPolicy``
    and always loads on CPU, so ``device`` has no effect on that path.

    Args:
        path: SB3 checkpoint zip file.
        legacy_layout_key: Set to ``legacy4_no_exit_v1`` to run the 4-D PPO migration. Other values
            load the checkpoint without migration.
        device: Device passed to SB3's ``load``. Not used by the legacy migration path.
        algo: Algorithm stored in the checkpoint, ``ppo`` or ``sac``, case-insensitive.

    Returns:
        Loaded SB3 model. Under the migration, a PPO model whose policy uses the archived classes.

    Raises:
        ValueError: If ``algo`` is unsupported, the migration is requested for a non-PPO
            checkpoint, the zip has no SB3 ``data`` record, the action space is not shape ``(4,)``,
            the policy kwargs are unreadable, or the feature extractor is outside the archived TCN
            family.
    """
    _install_pre_reorganization_checkpoint_modules()
    from learning.rl.ppo import LegacyClampedStdMultiInputPolicy
    from models.encoders import LegacyTCNEncoderV1, TCNEncoder

    normalized_algo = str(algo).strip().lower()
    algorithm = {"ppo": PPO, "sac": SAC}.get(normalized_algo)
    if algorithm is None:
        raise ValueError(f"unsupported SB3 checkpoint algorithm: {algo!r}")
    if legacy_layout_key != "legacy4_no_exit_v1":
        return cast(Any, algorithm).load(path, device=device)
    if normalized_algo != "ppo":
        raise ValueError("legacy4_no_exit_v1 migration is supported only for PPO checkpoints")
    with ZipFile(path) as archive:
        if "data" not in archive.namelist():
            raise ValueError(f"legacy checkpoint has no SB3 data record: {path}")
        data = json_to_data(archive.read("data").decode("utf-8"))
    action_space = data.get("action_space")
    if getattr(action_space, "shape", None) != (4,):
        raise ValueError("legacy4_no_exit_v1 requires a saved 4D action space")
    policy_kwargs = data.get("policy_kwargs")
    if not isinstance(policy_kwargs, dict):
        raise ValueError("legacy 4D checkpoint has no readable policy kwargs")
    extractor = policy_kwargs.get("features_extractor_class")
    if extractor not in (TCNEncoder, LegacyTCNEncoderV1):
        raise ValueError("legacy4_no_exit_v1 migration is defined only for the archived TCN family")
    migrated_kwargs = dict(policy_kwargs)
    if extractor is TCNEncoder:
        migrated_kwargs["features_extractor_class"] = LegacyTCNEncoderV1
    return PPO.load(
        path,
        device="cpu",
        custom_objects={
            "policy_class": LegacyClampedStdMultiInputPolicy,
            "policy_kwargs": migrated_kwargs,
        },
    )


def load_sb3_training_checkpoint(
    path: Path,
    *,
    env: Any,
    device: Any,
    algo: str = "ppo",
    require_receipt: bool = True,
    expected_identity: dict[str, Any] | None = None,
    maximum_timesteps: int | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
) -> Any:
    """Resume an SB3 training checkpoint on the caller's prepared environment.

    When a receipt exists at ``<path>.json``, it is validated against its recorded fit identity,
    the runtime sidecar at ``<path>.runtime`` is checked against the receipt's digest, and the
    model is loaded with ``force_reset=False`` and its runtime state restored. Without a receipt,
    behavior depends on ``require_receipt``.

    Args:
        path: SB3 checkpoint zip file. Its receipt and runtime sidecar are read beside it.
        env: Prepared vector environment attached to the loaded model.
        device: Device passed to SB3's ``load``.
        algo: Algorithm stored in the checkpoint, ``ppo`` or ``sac``, case-insensitive.
        require_receipt: When False and no ``<path>.json`` receipt exists, the model is loaded by
            SB3 alone, with no receipt validation and no runtime restore.
        expected_identity: Independently resolved fit identity, when available.
        maximum_timesteps: Registered upper bound for the checkpoint.
        expected_checkpoint_sha256: Pinned checkpoint digest for an admitted resume.
        expected_receipt_sha256: Pinned receipt digest for an admitted resume.

    Returns:
        Loaded SB3 model. With a receipt, its training runtime has been restored.

    Raises:
        ValueError: If ``algo`` is unsupported, the receipt is required but missing or unreadable,
            or the receipt has no ``identity`` mapping. Errors from receipt validation,
            ``load_training_runtime``, and ``restore_training_runtime`` also propagate, and the
            latter two raise ``ValueError`` on mismatch.
    """
    _install_pre_reorganization_checkpoint_modules()
    algorithm = {"ppo": PPO, "sac": SAC}.get(str(algo).strip().lower())
    if algorithm is None:
        raise ValueError(f"unsupported SB3 training checkpoint algorithm: {algo!r}")
    receipt_path = Path(f"{path}.json")
    if not require_receipt and not receipt_path.is_file():
        return cast(Any, algorithm).load(path, env=env, device=device, force_reset=False)
    from artifacts.identity import file_sha256

    if expected_checkpoint_sha256 is not None and file_sha256(path) != expected_checkpoint_sha256:
        raise ValueError("resume checkpoint differs from the admitted identity")
    if expected_receipt_sha256 is not None and file_sha256(receipt_path) != expected_receipt_sha256:
        raise ValueError("resume receipt differs from the admitted identity")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"resumable checkpoint receipt is missing or unreadable: {path}") from exc
    identity = receipt.get("identity") if isinstance(receipt, dict) else None
    if not isinstance(identity, dict):
        raise ValueError("resumable checkpoint receipt has no fit identity")
    if expected_identity is None and expected_checkpoint_sha256 is not None:
        raise ValueError("independent resume identity is required")
    budget = (
        maximum_timesteps
        if maximum_timesteps is not None
        else int(identity.get("requested_transitions", receipt.get("num_timesteps", 0)))
    )
    verified = validate_checkpoint_receipt(
        Path(path),
        expected_identity=expected_identity if expected_identity is not None else identity,
        maximum_timesteps=budget,
        require_training_runtime=True,
    )
    runtime = load_training_runtime(
        training_runtime_path(Path(path)),
        expected_sha256=str(verified["training_runtime_sha256"]),
    )
    model = cast(Any, algorithm).load(path, env=env, device=device, force_reset=False)
    if int(model.num_timesteps) != int(verified["num_timesteps"]):
        raise ValueError("checkpoint model timestep differs from the admitted receipt")
    restore_training_runtime(model, runtime)
    if expected_identity is not None and "studio_scope" in expected_identity:
        model._studio_resume_checkpoint = str(path)
    return model


def seed_sb3(seed: int) -> None:
    """Seed Torch's global RNG for reproducible SB3 sampling.

    ``torch.manual_seed`` seeds the CPU generator and every CUDA device. NumPy and Python's
    ``random`` module are not seeded here.

    Args:
        seed: Random seed used to make sampling reproducible.
    """
    torch.manual_seed(seed)


def seed_global_rngs(seed: int) -> None:
    """Seed NumPy, Python's ``random`` module, and torch's global RNG for a run.

    SB3 does not seed torch's global RNG, which network init and dropout draw from, so a run
    needs all three seeded to be reproducible.

    Args:
        seed: Random seed used to make sampling reproducible.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def validate_sb3_observation_schema(
    model: Any, expected_schema: Any, *, allow_legacy_v1: bool
) -> None:
    """Check a loaded SB3 model's observation schema against the required contract.

    Delegates to ``validate_model_observation_schema`` in ``learning.rl.agent``, which is imported
    at call time.

    Args:
        model: Loaded policy or algorithm instance.
        expected_schema: Required observation coordinate contract.
        allow_legacy_v1: Permit the explicitly supported legacy schema migration.

    Raises:
        Exception: Whatever ``validate_model_observation_schema`` raises when the schema does not
            match, including the legacy case when ``allow_legacy_v1`` is False.
    """
    from learning.rl.agent import validate_model_observation_schema

    validate_model_observation_schema(model, expected_schema, allow_legacy_v1=allow_legacy_v1)


def validate_sb3_overlay_action_schema(
    model: Any,
    expected_schema: Any,
    *,
    allow_legacy: bool,
    legacy_layout_key: str | None,
) -> Any:
    """Validate Box overlay metadata and adapt the supported legacy layout.

    Args:
        model: Loaded SB3 model to validate.
        expected_schema: Current overlay-action schema required by the run.
        allow_legacy: Permit an explicitly identified legacy checkpoint.
        legacy_layout_key: Exact legacy layout to accept when migration is enabled.

    Returns:
        ``LegacyFourToFiveActionAdapter`` wrapping the model when the legacy 4-D layout is migrated
        to the 5-D overlay schema, otherwise the model unchanged.

    Raises:
        ValueError: If the model's action space is not ``Box``.
        Exception: Whatever ``validate_model_action_schema`` raises when the schema does not match.
    """
    from learning.rl.agent import LegacyFourToFiveActionAdapter, validate_model_action_schema

    if not isinstance(getattr(model, "action_space", None), spaces.Box):
        raise ValueError("checkpoint action space must be Box for strategy overlay")
    migration = validate_model_action_schema(
        model,
        expected_schema,
        allow_legacy=allow_legacy,
        legacy_layout_key=legacy_layout_key,
    )
    if migration == "legacy4_no_exit_v1_to_overlay-action-v2-5":
        return LegacyFourToFiveActionAdapter(model)
    return model


def validate_sb3_discrete_action_schema(
    model: Any,
    expected_schema: Any,
    manifest_schema: dict[str, Any] | None,
    *,
    allow_legacy: bool,
    legacy_layout_key: str | None,
) -> None:
    """Validate discrete action-space width and persisted category meanings.

    Args:
        model: Loaded SB3 model to validate.
        expected_schema: Discrete action contract required by the run.
        manifest_schema: Action contract recorded in the source run manifest, or None.
        allow_legacy: Permit the explicit legacy-checkpoint path.
        legacy_layout_key: Exact legacy layout key required for that path.

    Raises:
        ValueError: If the model's action space is not ``Discrete``.
        Exception: Whatever ``validate_model_discrete_action_schema`` raises when the schema does
            not match.
    """
    from learning.rl.agent import validate_model_discrete_action_schema

    if not isinstance(getattr(model, "action_space", None), spaces.Discrete):
        raise ValueError("checkpoint must use a Discrete action space")
    validate_model_discrete_action_schema(
        model,
        expected_schema,
        manifest_schema,
        allow_legacy=allow_legacy,
        legacy_layout_key=legacy_layout_key,
    )


def is_sb3_box_model(model: Any) -> bool:
    """Return whether a loaded SB3 model declares a Box action space.

    Args:
        model: Loaded SB3 model, or any object with an ``action_space`` attribute.

    Returns:
        True when ``model.action_space`` is a ``gymnasium.spaces.Box``.
    """
    return isinstance(getattr(model, "action_space", None), spaces.Box)


def is_sb3_discrete_model(model: Any) -> bool:
    """Return whether a loaded SB3 model declares a Discrete action space.

    Args:
        model: Loaded SB3 model, or any object with an ``action_space`` attribute.

    Returns:
        True when ``model.action_space`` is a ``gymnasium.spaces.Discrete``.
    """
    return isinstance(getattr(model, "action_space", None), spaces.Discrete)


__all__ = [
    "is_sb3_box_model",
    "is_sb3_discrete_model",
    "load_sb3_checkpoint",
    "load_sb3_training_checkpoint",
    "seed_sb3",
    "validate_sb3_discrete_action_schema",
    "validate_sb3_observation_schema",
    "validate_sb3_overlay_action_schema",
]
