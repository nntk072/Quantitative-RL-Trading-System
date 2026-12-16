"""Causal Transformer sequence encoder."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn

from models.encoders.sequence_encoder_components import (
    ACCOUNT_EMB_DIM,
    AccountMLP,
    BaseFeaturesExtractor,
    _encode_valid_suffix,
    _resolve_account_dim,
    _valid_lengths,
)


class _PositionalEncoding(nn.Module):
    """Sinusoidal position embeddings held in a non-trainable buffer."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        """Precompute sine and cosine position vectors for up to ``max_len`` positions.

        Args:
            d_model: Embedding width. Must be even, because sine and cosine fill alternating columns.
            max_len: Number of positions precomputed. ``forward`` fails for longer sequences.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the registered sinusoidal position vectors to sequence tokens.

        Args:
            x: Token embeddings with shape ``[batch, time, d_model]``.

        Returns:
            Position-encoded tokens with the same shape as ``x``.
        """
        pe = cast(torch.Tensor, self.pe)
        return x + pe[:, : x.size(1)]


class TransformerEncoder(BaseFeaturesExtractor):
    """Causal Transformer encoder (standard PyTorch ``TransformerEncoderLayer``).

    An upper-triangular ``-inf`` mask makes each position attend only to ≤ t. Layers are
    pre-norm with GELU activations.

    Args:
        seq_len: Window length in bars used to precompute the causal mask. Longer windows
            are masked on demand.
        n_features: Number of input features per bar.
        latent_dim: Width of the encoded sequence representation.
        d_model: Width of the Transformer token embeddings. Must be divisible by ``nhead``
            and even.
        nhead: Number of attention heads per Transformer layer.
        num_layers: Number of stacked Transformer encoder layers.
        dim_feedforward: Width of the feed-forward network in each layer.
        dropout: Dropout probability used inside Transformer layers.
        account_dim: Expected account width, validated against the observation space.
            ``None`` infers the width from the observation space.
    """

    def __init__(
        self,
        observation_space: Any,
        seq_len: int = 60,
        n_features: int = 64,
        latent_dim: int = 128,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        account_dim: int | None = None,
    ) -> None:
        """Build the input projection, positional encoding, Transformer stack, and causal mask.

        The causal mask is registered as a persistent buffer, so ``seq_len`` is part of the
        saved state dict.

        Args:
            observation_space: Dict observation space with a 1-D ``account`` Box.
            seq_len: Window length in bars used to precompute the causal mask.
            n_features: Feature count per bar, which is the input width of the token projection.
            latent_dim: Width of the projected latent read at the last valid position.
            d_model: Token embedding width.
            nhead: Attention heads per layer; must divide ``d_model``.
            num_layers: Number of stacked Transformer encoder layers.
            dim_feedforward: Feed-forward width in each layer.
            dropout: Dropout probability inside each Transformer layer.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
        """
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.account_mlp = AccountMLP(resolved_account_dim)

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = _PositionalEncoding(d_model, max_len=max(seq_len, 512))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.proj = nn.Linear(d_model, latent_dim)

        mask = torch.triu(torch.ones(seq_len, seq_len) * float("-inf"), diagonal=1)
        self.register_buffer("_causal_mask", mask)

    def _get_mask(self, t: int, device: torch.device) -> torch.Tensor:
        """Return the additive causal mask for a sequence of length ``t``.

        Args:
            t: Sequence length of the group being encoded.
            device: Device for a freshly built mask when ``t`` exceeds the precomputed size.

        Returns:
            Float tensor ``[t, t]`` that is ``0`` on and below the diagonal and ``-inf`` above it.
        """
        causal_mask = cast(torch.Tensor, self._causal_mask)
        if t <= causal_mask.size(0):
            return causal_mask[:t, :t]
        mask = torch.triu(torch.ones(t, t, device=device) * float("-inf"), diagonal=1)
        return mask

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode sequence and account observations with causal self-attention.

        Non-finite values in ``seq`` are replaced with ``0`` before encoding. Each row is
        encoded over its valid suffix only, and the latent is read at the last valid position.

        Args:
            observations: Mapping with ``seq`` ``[batch, time, features]`` and
                ``account`` ``[batch, account_dim]``. An optional ``seq_mask`` marks real timesteps.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the latent followed by the account embedding.
        """
        seq = torch.nan_to_num(observations["seq"], nan=0.0, posinf=0.0, neginf=0.0)
        account = observations["account"]
        lengths = _valid_lengths(seq, observations)

        def _encode(valid: torch.Tensor) -> torch.Tensor:
            """Encode one group of valid suffixes with the causal Transformer.

            Args:
                valid: Valid suffixes ``[rows, length, features]``, all of one length.

            Returns:
                Latent vectors ``[rows, latent_dim]`` read at the last position.
            """
            # No padding remains in a length group, so the causal mask is the only mask needed.
            hidden_in = self.pos_enc(self.input_proj(valid))
            causal = self._get_mask(hidden_in.size(1), hidden_in.device)
            hidden = self.transformer(hidden_in, mask=causal)
            return cast(torch.Tensor, self.proj(hidden[:, -1, :]))

        latent = _encode_valid_suffix(seq, lengths, _encode)
        return torch.cat([latent, self.account_mlp(account)], dim=1)
