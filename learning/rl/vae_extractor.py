"""SB3 feature-extractor adapter for the reusable VAE architecture."""

from __future__ import annotations

from typing import Any

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from models.auxiliary.vae import VAE


class VAEFeatureExtractor(BaseFeaturesExtractor):
    """Expose the VAE latent and the account vector as one SB3 feature vector.

    The output is ``[latent, account]``, with width ``latent_dim + account_width``. The latent is
    the encoder posterior mean, taken from ``vae_z`` when present or computed from ``pre_ny_seq``.
    """

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        vae: VAE,
        freeze: bool = True,
        account_dim: int | None = None,
    ) -> None:
        """Validate the account width, store the VAE, and freeze its parameters when requested.

        Args:
            observation_space: Dict observation space with a 1-D ``account`` Box.
            vae: VAE whose encoder supplies the latent. Its parameters are modified in place when
                ``freeze`` is true.
            freeze: Whether to set ``requires_grad`` to false on every VAE parameter.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.

        Raises:
            TypeError: If the observation space is not a Dict, or ``account`` is not a Box with a shape.
            ValueError: If ``account_dim`` is given and differs from the observed account width.
        """
        if not isinstance(observation_space, spaces.Dict):
            raise TypeError("VAEFeatureExtractor requires a Dict observation space")
        account_space = observation_space.spaces.get("account")
        if not isinstance(account_space, spaces.Box) or account_space.shape is None:
            raise TypeError("observation space must contain a Box account vector")
        observed_account_dim = int(account_space.shape[0])
        if account_dim is not None and int(account_dim) != observed_account_dim:
            raise ValueError(
                f"account_dim {account_dim} does not match observation space width "
                f"{observed_account_dim}"
            )
        super().__init__(
            observation_space, features_dim=vae.encoder.latent_dim + observed_account_dim
        )
        self.vae = vae
        self.freeze = freeze
        if freeze:
            for parameter in vae.parameters():
                parameter.requires_grad = False

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the VAE latent followed by the account vector.

        The latent is ``vae_z`` when that key is present. Otherwise it is the encoder posterior
        mean of ``pre_ny_seq``, computed on the VAE's device without sampling. The latent is moved
        to the account tensor's device before concatenation.

        Args:
            observations: Mapping with ``account`` and either ``vae_z`` (a precomputed latent)
                or ``pre_ny_seq`` (a sequence ``[batch, seq_len, n_features]``).

        Returns:
            Tensor ``[batch, latent_dim + account_width]``.
        """
        account = observations["account"]
        if "vae_z" in observations:
            latent = observations["vae_z"]
        else:
            pre_ny_seq = observations["pre_ny_seq"]
            latent, _ = self.vae.encode(pre_ny_seq.to(next(self.vae.parameters()).device))
        if latent.device != account.device:
            latent = latent.to(account.device)
        return torch.cat([latent, account], dim=1)


__all__ = ["VAEFeatureExtractor"]
