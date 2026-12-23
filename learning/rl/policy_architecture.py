"""Parameter accounting for trained actor-critic policies.

The learned policies are Stable-Baselines3 actor-critic networks that share one features extractor.
SB3 registers that extractor, and the trade-setup action head, under several attribute names, so a saved
state dict lists the same tensors more than once. This module keeps one copy of each stored tensor and groups
the copies into the architectural blocks used to describe a policy, so that encoder and head sizes can be
reported without double counting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

POLICY_BLOCK_RULES: tuple[tuple[str, str], ...] = (
    ("features_extractor.account_mlp", "Account embedding"),
    ("features_extractor.tcn", "Single-stream temporal encoder"),
    ("features_extractor.branches", "Per-timeframe temporal encoders"),
    ("features_extractor.timeframe_embedding", "Timeframe embedding"),
    ("features_extractor.cross_timeframe", "Cross-timeframe transformer"),
    ("features_extractor.market_norm", "Market normalisation"),
    ("features_extractor.proj", "Latent projection"),
    ("mlp_extractor.policy_net", "Policy trunk"),
    ("mlp_extractor.value_net", "Value trunk"),
    ("action_net.trade_setup_logits", "Trade-setup logits"),
    ("action_net.trade_setup_embedding", "Trade-setup embedding"),
    ("action_net.execution_body", "Execution body"),
    ("action_net.continuous_mean", "Continuous action mean"),
    ("action_net.execution_categorical_logits", "Execution categorical logits"),
    ("action_net", "Discrete action logits"),
    ("value_net", "Value output"),
    ("log_std", "Continuous log standard deviation"),
    ("account_value_weight", "Account value term"),
)

ENCODER_BLOCK_LABELS: frozenset[str] = frozenset(
    {
        "Account embedding",
        "Single-stream temporal encoder",
        "Per-timeframe temporal encoders",
        "Timeframe embedding",
        "Cross-timeframe transformer",
        "Market normalisation",
        "Latent projection",
    }
)


@dataclass(frozen=True)
class ParameterBlock:
    """One architectural block of a policy.

    Attributes:
        label: Block name, as given by the rule that matched its tensors.
        tensors: Number of stored tensors in the block.
        parameters: Number of scalar parameters in the block.
    """

    label: str
    tensors: int
    parameters: int


def unique_parameter_tensors(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep one state-dict key per stored tensor.

    Tensors that share storage, offset, shape and stride are the same parameter registered under several names.
    Keys are visited in sorted order, so the retained name is the same on every call.

    Args:
        state_dict: Mapping from parameter name to tensor, as returned by ``torch.nn.Module.state_dict``.

    Returns:
        Mapping from the retained parameter name to its tensor.
    """
    seen: set[tuple[Any, ...]] = set()
    kept: dict[str, torch.Tensor] = {}
    for key in sorted(state_dict):
        tensor = state_dict[key]
        identity = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
        )
        if identity in seen:
            continue
        seen.add(identity)
        kept[key] = tensor
    return kept


def _block_label(key: str, rules: tuple[tuple[str, str], ...]) -> str:
    """Return the label of the first rule whose prefix names the parameter.

    Args:
        key: Parameter name, dotted from the module path.
        rules: Ordered ``(prefix, label)`` pairs; the first matching prefix wins.

    Returns:
        The label of the matching rule.

    Raises:
        ValueError: If no rule matches, so that no parameter is left out of the accounting.
    """
    for prefix, label in rules:
        if key == prefix or key.startswith(prefix + "."):
            return label
    raise ValueError(f"no architecture block matches parameter {key!r}")


def policy_parameter_blocks(
    state_dict: Mapping[str, torch.Tensor],
    rules: tuple[tuple[str, str], ...] = POLICY_BLOCK_RULES,
) -> tuple[ParameterBlock, ...]:
    """Group the unique tensors of a policy into architectural blocks.

    Args:
        state_dict: Mapping from parameter name to tensor, as saved in a policy checkpoint.
        rules: Ordered ``(prefix, label)`` pairs. The first matching prefix assigns the block.

    Returns:
        Blocks in rule order, with only the blocks that have at least one tensor.

    Raises:
        ValueError: If a parameter matches no rule.
    """
    tensors: dict[str, int] = {}
    parameters: dict[str, int] = {}
    for key, tensor in unique_parameter_tensors(state_dict).items():
        label = _block_label(key, rules)
        tensors[label] = tensors.get(label, 0) + 1
        parameters[label] = parameters.get(label, 0) + int(tensor.numel())
    ordered: list[str] = []
    for _, label in rules:
        if label in parameters and label not in ordered:
            ordered.append(label)
    return tuple(ParameterBlock(label, tensors[label], parameters[label]) for label in ordered)


def total_parameter_count(blocks: tuple[ParameterBlock, ...]) -> int:
    """Return the number of scalar parameters across all blocks.

    Args:
        blocks: Blocks from ``policy_parameter_blocks``.

    Returns:
        The total count of scalar parameters.
    """
    return sum(block.parameters for block in blocks)


def encoder_parameter_count(
    blocks: tuple[ParameterBlock, ...],
    encoder_labels: frozenset[str] = ENCODER_BLOCK_LABELS,
) -> int:
    """Return the number of parameters in the shared observation encoder.

    Args:
        blocks: Blocks from ``policy_parameter_blocks``.
        encoder_labels: Labels that belong to the features extractor.

    Returns:
        Sum of the parameters of the encoder blocks.
    """
    return sum(block.parameters for block in blocks if block.label in encoder_labels)
