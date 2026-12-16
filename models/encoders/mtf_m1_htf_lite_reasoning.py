"""M1 TCN with lightweight history-aware higher-timeframe tokens."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from models.encoders.mtf import _CausalTCN
from models.encoders.mtf_efficiency_components import (
    MTFReasoningOutput,
    batch_mask,
    latest_two_valid,
    observation_streams,
)


class M1TCNHTFLiteReasoningEncoder(MTFReasoningOutput):
    """M1 TCN plus one history token per higher timeframe, built from a shared small MLP.

    Each higher-timeframe stream is projected per timestep by its own linear adapter. Its
    token is the MLP output over three features: the latest valid projected value, the
    masked mean over valid steps, and the change from the previous valid step. Invalid
    timesteps are zeroed before every reduction.
    """

    encoder_id = "mtf_m1_tcn_htf_lite_reasoning"

    def __init__(
        self,
        observation_space: Any,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (128, 128, 256, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
        account_dim: int | None = None,
        attention_heads: int = 4,
        feedforward_dim: int = 256,
        adapter_dim: int = 32,
    ) -> None:
        """Build the M1 TCN, per-timeframe adapters, the shared history MLP, and the attention head.

        Args:
            observation_space: Dict observation space with the M1 ``seq`` pair, any higher-timeframe
                ``seq_<tf>``/``mask_<tf>`` pairs, and ``account``.
            latent_dim: Width of the M1 token, the history tokens, and the pooled market vector.
            channels: Output width of each block in the M1 TCN.
            kernel_size: Temporal convolution kernel width for the M1 TCN.
            dropout: Dropout probability in the M1 TCN and the attention layer.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
            attention_heads: Number of attention heads. Must divide ``latent_dim``.
            feedforward_dim: Feed-forward width of the attention layer.
            adapter_dim: Output width of each higher-timeframe adapter. The shared MLP takes
                three times this width.

        Raises:
            ValueError: If ``adapter_dim`` is below 1, or if ``latent_dim`` is not divisible by
                ``attention_heads``. The stream checks in ``observation_streams`` also apply.
        """
        if adapter_dim < 1:
            raise ValueError("adapter_dim must be positive")
        super().__init__(
            observation_space,
            latent_dim=latent_dim,
            account_dim=account_dim,
            attention_heads=attention_heads,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )
        self.streams = observation_streams(observation_space)
        self.adapter_dim = adapter_dim
        self.branch_count = len(self.streams)
        self.shared_core = False
        self.m1_tcn = _CausalTCN(
            self.streams[0][3], latent_dim, tuple(channels), kernel_size, dropout
        )
        self.htf_adapters = nn.ModuleList(
            nn.Linear(feature_count, adapter_dim) for _, _, _, feature_count in self.streams[1:]
        )
        self.htf_summary = nn.Sequential(
            nn.Linear(adapter_dim * 3, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.channels = tuple(channels)
        self.kernel_size = kernel_size

    @property
    def encoder_provenance(self) -> dict[str, Any]:
        """Describe this encoder's architecture for checkpoint provenance.

        Returns:
            Dict with ``encoder_id``, ``adapter_width``, ``branch_count``, ``shared_core``,
            ``token_dim``, ``latent_dim``, ``attention_heads``, ``attention_feedforward_dim``,
            and ``htf_summary_type`` (``"latest_masked_mean_and_change_shared_mlp"``).
        """
        return {
            "encoder_id": self.encoder_id,
            "adapter_width": self.adapter_dim,
            "branch_count": self.branch_count,
            "shared_core": self.shared_core,
            "token_dim": self.latent_dim,
            "latent_dim": self.latent_dim,
            "attention_heads": self.attention_heads,
            "attention_feedforward_dim": self.feedforward_dim,
            "htf_summary_type": "latest_masked_mean_and_change_shared_mlp",
        }

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the M1 history and attend over the M1 and higher-timeframe tokens.

        A stream is valid for a row when its mask has at least one valid timestep. The M1
        token is valid when any M1 timestep is valid.

        Args:
            observations: Mapping with the M1 ``seq`` ``[batch, time, features]`` and
                ``seq_mask`` pair, each higher-timeframe ``seq_<tf>``/``mask_<tf>`` pair, and
                ``account`` ``[batch, account_dim]``.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the fused token latent followed by the
            account embedding.
        """
        m1_key, m1_mask_key, _, _ = self.streams[0]
        m1_token = self.m1_tcn(observations[m1_key], observations[m1_mask_key])
        tokens = [m1_token]
        validity = [
            batch_mask(observations[m1_mask_key], m1_token.shape[0], observations[m1_key].shape[1])
            .to(m1_token.device)
            .any(dim=1)
        ]
        for adapter, (seq_key, mask_key, _, _) in zip(
            self.htf_adapters, self.streams[1:], strict=True
        ):
            seq = observations[seq_key]
            mask = batch_mask(observations[mask_key], seq.shape[0], seq.shape[1]).to(seq.device)
            valid_rows = mask.unsqueeze(-1)
            clean_seq = torch.where(valid_rows, seq, torch.zeros_like(seq))
            projected = adapter(clean_seq)
            projected = torch.where(valid_rows, projected, torch.zeros_like(projected))
            latest, previous, has_values = latest_two_valid(projected, mask)
            counts = mask.sum(dim=1, keepdim=True)
            has_previous = (counts >= 2).to(projected.dtype)
            mean = projected.sum(dim=1) / counts.clamp_min(1).to(projected.dtype)
            delta = (latest - previous) * has_previous
            summary = torch.cat((latest, mean, delta), dim=-1)
            tokens.append(self.htf_summary(summary))
            validity.append(has_values)
        token_tensor = torch.stack(tokens, dim=1)
        valid_tensor = torch.stack(validity, dim=1)
        return self.finish(token_tensor, valid_tensor, observations["account"])


__all__ = ["M1TCNHTFLiteReasoningEncoder"]
