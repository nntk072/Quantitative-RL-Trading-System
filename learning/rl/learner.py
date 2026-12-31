"""Stable-Baselines3 implementation of the workflow-facing learner port."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from artifacts.contracts import ArtifactRef
from learning.contracts import FitRequest, FitResult, Learner
from learning.rl.checkpoint_runtime import callbacks_with_restored_runtime


def save_sb3_checkpoint(model: Any, path: str | Path) -> None:
    """Save an SB3 model, excluding its training hooks and callback runtime attributes.

    The excluded names are bound training methods and callback state. SB3 writes a zip archive
    and appends ``.zip`` when ``path`` has no ``.zip`` suffix.

    Args:
        model: SB3 model to save.
        path: Destination path for the checkpoint archive.
    """
    model.save(
        path,
        exclude=[
            "train",
            "learn",
            "collect_rollouts",
            "_checkpoint_callback_root",
            "_pending_training_callback_states",
            "_studio_resume_checkpoint",
        ],
    )


class SB3Learner:
    """Fit one prepared SB3 model/environment pair and persist its checkpoint."""

    def __init__(
        self,
        model: Any,
        *,
        callbacks: Any,
        checkpoint_path: str | Path,
        log_interval: int,
        reset_num_timesteps: bool,
    ) -> None:
        """Store the prepared model, its callbacks, the checkpoint path, and the logging options.

        Args:
            model: Prepared SB3 model bound to its environment.
            callbacks: Callbacks passed to ``model.learn`` on each fit that trains.
            checkpoint_path: Path where the checkpoint is saved. SB3 writes ``<path>.zip``.
            log_interval: Passed to ``model.learn`` as ``log_interval``.
            reset_num_timesteps: Passed to ``model.learn``. When true, the step counter restarts.
        """
        self.model = model
        self.callbacks = callbacks
        self.checkpoint_path = Path(checkpoint_path)
        self.log_interval = log_interval
        self.reset_num_timesteps = reset_num_timesteps

    def fit(self, request: FitRequest) -> FitResult:
        """Train for the requested steps, save the checkpoint, and return its SHA-256 identity.

        A request with ``requested_steps`` of 0 skips training and only re-saves the model. The
        checkpoint file is ``<checkpoint_path>.zip`` when that file exists, and ``checkpoint_path``
        otherwise.

        Args:
            request: Fit request. Its ``requested_steps`` is the number of additional steps to train.

        Returns:
            FitResult whose artifact carries the checkpoint file name and SHA-256 digest. Its
            ``training_steps`` is the model's ``num_timesteps`` after the fit.
        """
        if request.requested_steps:
            callbacks = callbacks_with_restored_runtime(self.callbacks, self.model)
            self.model.learn(
                total_timesteps=request.requested_steps,
                callback=callbacks,
                log_interval=self.log_interval,
                reset_num_timesteps=self.reset_num_timesteps,
            )
        save_sb3_checkpoint(self.model, self.checkpoint_path)
        saved_path = Path(f"{self.checkpoint_path}.zip")
        if not saved_path.is_file():
            saved_path = self.checkpoint_path
        digest_builder = hashlib.sha256()
        with saved_path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
        return FitResult(
            artifact=ArtifactRef(
                key=f"checkpoint:{saved_path.name}",
                media_type="application/zip",
                sha256=digest,
            ),
            dataset=request.dataset,
            config_identity=request.config_identity,
            input_schema_version=request.input_schema_version,
            requested_steps=request.requested_steps,
            training_steps=int(self.model.num_timesteps),
        )


def build_sb3_learner(
    model: Any,
    *,
    callbacks: Any,
    checkpoint_path: str | Path,
    log_interval: int,
    reset_num_timesteps: bool,
) -> Learner:
    """Return an ``SB3Learner`` for a prepared model, forwarding every argument unchanged.

    Args:
        model: Prepared SB3 model bound to its environment.
        callbacks: Callbacks passed to ``model.learn`` on each fit that trains.
        checkpoint_path: Path where the checkpoint is saved.
        log_interval: Passed to ``model.learn`` as ``log_interval``.
        reset_num_timesteps: Passed to ``model.learn``.

    Returns:
        ``SB3Learner`` that implements the ``Learner`` protocol.
    """
    return SB3Learner(
        model,
        callbacks=callbacks,
        checkpoint_path=checkpoint_path,
        log_interval=log_interval,
        reset_num_timesteps=reset_num_timesteps,
    )


__all__ = ["SB3Learner", "build_sb3_learner", "save_sb3_checkpoint"]
