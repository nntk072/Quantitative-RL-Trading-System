"""Verify legacy 3D Conv1d MTF checkpoints load into channels-last Conv2d blocks."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces

from models.encoders.mtf import _CausalTCN, _upgrade_legacy_conv1d_state_dict
from models.encoders.mtf_reasoning import MTFReasoningEncoder
from models.encoders.tcn import _TemporalBlock


def test_causal_tcn_loads_legacy_3d_conv1d_weights_with_exact_parity() -> None:
    torch.manual_seed(0)
    obs_space = spaces.Dict(
        {
            "seq": spaces.Box(low=-10.0, high=10.0, shape=(12, 8), dtype=np.float32),
            "seq_mask": spaces.Box(low=0.0, high=1.0, shape=(12,), dtype=np.float32),
            "account": spaces.Box(low=-10.0, high=10.0, shape=(10,), dtype=np.float32),
        }
    )
    encoder = MTFReasoningEncoder(
        obs_space, latent_dim=16, channels=(8, 16), kernel_size=3, dropout=0.0
    )
    encoder.eval()

    # Build a legacy 1D _TemporalBlock stack with identical random weights
    legacy_tcn = torch.nn.Sequential(
        _TemporalBlock(8, 8, kernel_size=3, dilation=1, dropout=0.0),
        _TemporalBlock(8, 16, kernel_size=3, dilation=2, dropout=0.0),
    )
    legacy_tcn.eval()
    legacy_state = legacy_tcn.state_dict()

    branch: _CausalTCN = encoder.branches[0]  # type: ignore[assignment]
    branch.tcn.load_state_dict(legacy_state, strict=True)

    seq = torch.randn(4, 12, 8, dtype=torch.float32)
    mask = torch.ones(4, 12, dtype=torch.float32)
    mask[1, :3] = 0.0

    with torch.no_grad():
        # Reference 1D forward
        lengths = mask.sum(dim=1).long()
        starts = seq.shape[1] - lengths
        is_valid = torch.arange(seq.shape[1]).unsqueeze(0) >= starts.unsqueeze(1)
        keep1d = is_valid.unsqueeze(1).to(dtype=seq.dtype)
        h1d = seq.transpose(1, 2) * keep1d
        for block in legacy_tcn:
            assert isinstance(block, _TemporalBlock)
            res = h1d if block.downsample is None else block.downsample(h1d)
            h1d = block.net[:4](h1d) * keep1d
            h1d = block.net[4:](h1d) * keep1d
            h1d = block.relu(h1d + res) * keep1d
        ref = branch.proj(h1d[:, :, -1])

        out = branch(seq, mask)

    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    mixed_state = {"other.weight": torch.randn(2, 2, 2), "target.weight": torch.randn(2, 2, 3)}
    _upgrade_legacy_conv1d_state_dict(branch.tcn, mixed_state, "target.", {}, True, [], [], [])
    assert mixed_state["other.weight"].ndim == 3
    assert mixed_state["target.weight"].ndim == 4
