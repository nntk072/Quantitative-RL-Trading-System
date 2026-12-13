"""Export a policy's float32 tensors as a safetensors checkpoint with its typed manifest.

The export is a second artifact beside the training checkpoint. It does not replace the SB3 format,
which is kept as decided (see the goal decisions log, D3). It needs no dependency: the container is
written by :mod:`artifacts.safetensors_format` and the manifest by :mod:`artifacts.typed_manifests`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np

from .safetensors_format import read_safetensors, write_safetensors
from .typed_manifests import CheckpointManifest, ManifestError, verify_checkpoint_file


def export_checkpoint(
    tensors: Mapping[str, np.ndarray[Any, Any]],
    *,
    kind: str,
    step: int,
    attempt_id: str,
) -> tuple[bytes, CheckpointManifest]:
    """Write tensors as safetensors bytes and the manifest that names them.

    Args:
        tensors: Parameter names mapped to float32-convertible arrays.
        kind: ``full_resume`` or ``inference_only``.
        step: Completed training steps when the tensors were taken.
        attempt_id: Attempt that produced the tensors.

    Returns:
        The safetensors bytes and the checkpoint manifest whose digest names them.
    """
    data = write_safetensors(tensors, metadata={"kind": kind, "attempt_id": attempt_id})
    manifest = CheckpointManifest(
        kind=kind,
        sha256=hashlib.sha256(data).hexdigest(),
        step=step,
        attempt_id=attempt_id,
    )
    return data, manifest


def load_checkpoint(data: bytes, manifest: CheckpointManifest) -> dict[str, np.ndarray[Any, Any]]:
    """Check the bytes against the manifest, then read the tensors.

    Args:
        data: Safetensors bytes.
        manifest: Manifest that names them.

    Returns:
        The tensors keyed by name.

    Raises:
        ManifestError: If the digest differs or the metadata disagrees with the manifest.
    """
    verify_checkpoint_file(manifest, data)
    tensors, metadata = read_safetensors(data)
    if metadata.get("kind") != manifest.kind or metadata.get("attempt_id") != manifest.attempt_id:
        raise ManifestError("checkpoint metadata disagrees with its manifest")
    return dict(tensors)


__all__ = ["export_checkpoint", "load_checkpoint"]
