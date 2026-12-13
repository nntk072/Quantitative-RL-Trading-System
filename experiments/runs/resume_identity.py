"""Variant identity of one experiment-run job: the run and resume identities its executor uses.

The experiment-run executor keys jobs by variant and seed. This module resolves the variant
with the component registry, with the same budget and run-scoped overrides the training worker
receives, and returns the registry identity of that seeded run. The executor records the resume
identity in each attempt's provenance and refuses to reuse an interrupted attempt's checkpoint
unless the recorded identity is the same.

Resolution is offline: it reads the configuration and the variant catalog, and it submits nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from training.configuration.variant_registry import EffectiveVariant
from training.configuration.variant_resolution import VariantError, resolve_effective_variant


def job_effective_variant(
    variant: str,
    seed: int,
    *,
    steps: int,
    config_overrides: Sequence[str] = (),
    vae_path: str | Path | None = None,
) -> tuple[EffectiveVariant | None, str | None]:
    """Resolve a job's variant with the registry, or explain why it has no identity.

    Args:
        variant: Variant name from the experiment-run variant list.
        seed: Seed of the job; the registry declares it as the variant's seed.
        steps: Training budget the worker receives for this run.
        config_overrides: Run-scoped ``key=value`` override lines the worker receives.
        vae_path: VAE checkpoint the worker receives, when the variant uses one.

    Returns:
        The effective variant, or ``None`` with the reason when it cannot be resolved with a
        complete identity.
    """
    try:
        effective = resolve_effective_variant(
            variant,
            steps=steps,
            seeds=[seed],
            vae_path=str(vae_path) if vae_path else None,
            config_overrides=list(config_overrides),
        )
    except (VariantError, OSError, ValueError) as exc:
        return None, f"variant identity unavailable: {exc}"
    if not effective.identity_complete:
        return None, "variant identity incomplete: an input was not hashed"
    return effective, None


__all__ = ["job_effective_variant"]
