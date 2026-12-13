"""GRU sequence encoder."""

from __future__ import annotations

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


class GRUEncoder(BaseFeaturesExtractor):
    """Unidirectional GRU encoder that reads a bar window and emits its last hidden state.

    Each row is run through the GRU over its valid suffix only, so left padding is not
    processed. The unidirectional GRU keeps every output causal. The final hidden state
    is projected to ``latent_dim``.

    Args:
        seq_len: Observation window length in bars.
        n_features: Number of input features per bar.
        latent_dim: Width of the encoded sequence representation.
        hidden_size: Width of the GRU hidden state.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout probability between GRU layers; ignored when ``num_layers`` is 1.
        account_dim: Expected account width, validated against the observation space.
            ``None`` infers the width from the observation space.
    """

    def __init__(
        self,
        observation_space: Any,
        seq_len: int = 128,
        n_features: int = 64,
        latent_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        account_dim: int | None = None,
    ) -> None:
        """Build the GRU, the account embedding, and the latent projection.

        Args:
            observation_space: Dict observation space with a 1-D ``account`` Box.
            seq_len: Bars per input window. Stored on the module; no layer is sized from it.
            n_features: Feature count per bar, which is the GRU input width.
            latent_dim: Width of the projected latent from the final GRU state.
            hidden_size: Width of each GRU layer's hidden state.
            num_layers: Number of stacked GRU layers.
            dropout: Dropout probability between GRU layers; ignored when ``num_layers`` is 1.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
        """
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.account_mlp = AccountMLP(resolved_account_dim)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.proj = nn.Linear(hidden_size, latent_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode sequence and account observations into one policy feature vector.

        Args:
            observations: Mapping with ``seq`` ``[batch, time, features]`` and
                ``account`` ``[batch, account_dim]``. An optional ``seq_mask`` marks real timesteps.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the latent followed by the account embedding.
        """
        seq = observations["seq"]
        account = observations["account"]
        lengths = _valid_lengths(seq, observations)

        def _encode(valid: torch.Tensor) -> torch.Tensor:
            """Encode one group of valid suffixes into latent vectors.

            Args:
                valid: Valid suffixes ``[rows, length, features]``, all of one length.

            Returns:
                Latent vectors ``[rows, latent_dim]``.
            """
            hidden, _ = self.gru(valid)
            return cast(torch.Tensor, self.proj(hidden[:, -1, :]))

        latent = _encode_valid_suffix(seq, lengths, _encode)
        return torch.cat([latent, self.account_mlp(account)], dim=1)
