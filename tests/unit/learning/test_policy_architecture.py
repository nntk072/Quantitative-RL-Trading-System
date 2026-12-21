"""Tests for the parameter accounting of trained policies."""

from __future__ import annotations

import io

import pytest
import torch

from learning.rl.policy_architecture import (
    encoder_parameter_count,
    policy_parameter_blocks,
    total_parameter_count,
    unique_parameter_tensors,
)

RULES = (
    ("features_extractor", "Encoder"),
    ("mlp_extractor.policy_net", "Policy trunk"),
    ("action_net", "Action logits"),
)


class _SharedExtractorPolicy(torch.nn.Module):
    """A policy whose features extractor is also registered under a second name, as SB3 does."""

    def __init__(self) -> None:
        super().__init__()
        self.features_extractor = torch.nn.Linear(4, 3)
        self.pi_features_extractor = self.features_extractor
        self.mlp_extractor = torch.nn.Module()
        self.mlp_extractor.policy_net = torch.nn.Linear(3, 2)
        self.action_net = torch.nn.Linear(2, 5)


def test_shared_extractor_is_counted_once() -> None:
    """A tensor registered under two names is kept once, under the name sorted first."""
    state = _SharedExtractorPolicy().state_dict()
    kept = unique_parameter_tensors(state)

    assert sorted(kept) == sorted(
        [
            "action_net.bias",
            "action_net.weight",
            "features_extractor.bias",
            "features_extractor.weight",
        ]
        + ["mlp_extractor.policy_net.bias", "mlp_extractor.policy_net.weight"]
    )


def test_shared_extractor_survives_a_save_and_load() -> None:
    """Aliasing written by ``torch.save`` is still detected after loading, as in a checkpoint file."""
    buffer = io.BytesIO()
    torch.save(_SharedExtractorPolicy().state_dict(), buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=True)

    assert len(unique_parameter_tensors(loaded)) == 6


def test_blocks_and_totals_match_the_module_parameters() -> None:
    """Block sizes add up to the parameters of the module, with the shared extractor counted once."""
    policy = _SharedExtractorPolicy()
    blocks = policy_parameter_blocks(policy.state_dict(), rules=RULES)

    expected = {
        "Encoder": (2, 4 * 3 + 3),
        "Policy trunk": (2, 3 * 2 + 2),
        "Action logits": (2, 2 * 5 + 5),
    }
    assert {block.label: (block.tensors, block.parameters) for block in blocks} == expected
    assert total_parameter_count(blocks) == sum(p.numel() for p in policy.parameters())
    assert encoder_parameter_count(blocks, encoder_labels=frozenset({"Encoder"})) == 15


def test_blocks_follow_rule_order_not_dictionary_order() -> None:
    """Blocks are reported in the order of the rules, whatever the order of the state dict."""
    state = {
        "action_net.weight": torch.zeros(5, 2),
        "features_extractor.weight": torch.zeros(3, 4),
    }
    labels = [block.label for block in policy_parameter_blocks(state, rules=RULES)]

    assert labels == ["Encoder", "Action logits"]


def test_unmatched_parameter_is_rejected() -> None:
    """A parameter that no rule names raises, so that no part of a policy is left out of the accounting."""
    with pytest.raises(ValueError, match="surprise"):
        policy_parameter_blocks({"surprise.weight": torch.zeros(2)}, rules=RULES)
