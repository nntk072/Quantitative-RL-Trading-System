"""Model-specific mixed precision adaptation without hardware discovery."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from models.encoders.transformer import TransformerEncoder


def enable_extractor_autocast(extractor: nn.Module, dtype: torch.dtype | None) -> None:
    """Replace ``extractor.forward`` in place with a wrapper that runs under the given autocast dtype.

    The wrapper always returns float32 features. Nothing is wrapped when ``dtype`` is
    ``None``, when the extractor is already wrapped, or when it is a ``TransformerEncoder``.
    A successful wrap sets ``_amp_wrapped`` on the extractor.

    Args:
        extractor: Encoder whose ``forward`` attribute is replaced.
        dtype: Autocast dtype (for example ``torch.float16``), or ``None`` to leave the extractor unchanged.

    Raises:
        TypeError: Raised by the installed wrapper when it is called, not by this function. It
            is raised if the wrapped ``forward`` returns something other than a ``torch.Tensor``.
        FloatingPointError: Raised by the installed wrapper when it is called, not by this
            function. It is raised when fp16 output stays non-finite after the fp32 retry.
    """
    # Transformer attention in bf16 can NaN under PPO's large rollout batches; never wrap it.
    if isinstance(extractor, TransformerEncoder):
        return
    if getattr(extractor, "_amp_wrapped", False):
        return
    if dtype is None:
        return
    original_forward = extractor.forward

    def forward_amp(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Run the wrapped extractor and return float32 features.

        With ``float16`` and gradients enabled, the extractor runs in fp32 without autocast.
        Otherwise it runs under CUDA autocast, and a non-finite ``float16`` result is
        recomputed once in fp32.

        Args:
            *args: Positional inputs forwarded to the original ``forward``.
            **kwargs: Keyword inputs forwarded to the original ``forward``.

        Returns:
            Float32 features from the wrapped extractor.

        Raises:
            TypeError: If the original ``forward`` does not return a ``torch.Tensor``.
            FloatingPointError: If the fp32 recomputation is still non-finite.
        """
        # SB3's PPO step has no GradScaler, so fp16 autograd can overflow gradients and corrupt actor logits.
        if dtype == torch.float16 and torch.is_grad_enabled():
            output = original_forward(*args, **kwargs)
            if not isinstance(output, torch.Tensor):
                raise TypeError("autocast feature extractors must return a torch.Tensor")
            return output.float()
        with torch.autocast(device_type="cuda", dtype=dtype):
            output = original_forward(*args, **kwargs)
        if not isinstance(output, torch.Tensor):
            raise TypeError("autocast feature extractors must return a torch.Tensor")
        if dtype == torch.float16 and not torch.isfinite(output).all().item():
            # V100 fp16 has a narrow exponent range; retry the pass in fp32 before it reaches the logits.
            output = original_forward(*args, **kwargs)
            if not isinstance(output, torch.Tensor):
                raise TypeError("autocast feature extractors must return a torch.Tensor")
            if not torch.isfinite(output).all().item():
                raise FloatingPointError(
                    "feature extractor returned non-finite features in fp16 autocast and fp32"
                )
        return output.float()

    extractor.forward = forward_amp
    cast(Any, extractor)._amp_wrapped = True


__all__ = [
    "enable_extractor_autocast",
]
