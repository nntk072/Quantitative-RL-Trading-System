"""Masked-category representation and the prevalidated-mask eligibility guard.

Synthetic tensors only. No market data, checkpoint or GPU is used.
"""

from __future__ import annotations

import pytest
import torch

from decisioning.trade_setup import TRADE_SETUP_CATEGORY_COUNT
from learning.rl.hybrid import (
    HybridActorHeads,
    HybridBoxDistribution,
    masked_category_logit,
    masks_prevalidated,
)

COORDINATES = ("trade_setup", "risk", "exit")


def _distribution(
    seed: int,
) -> tuple[HybridBoxDistribution, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    torch.manual_seed(seed)
    actor = HybridActorHeads(4, COORDINATES, {})
    distribution = HybridBoxDistribution(actor, len(COORDINATES))
    means, logits = actor(torch.randn(2, 4))
    log_std = torch.zeros(len(actor.continuous_indices))
    return distribution, means, logits, log_std


def _mask(rows: list[list[int]]) -> torch.Tensor:
    mask = torch.zeros((len(rows), TRADE_SETUP_CATEGORY_COUNT), dtype=torch.float32)
    for row, columns in enumerate(rows):
        for column in columns:
            mask[row, column] = 1.0
    return mask


def test_masked_category_logit_is_the_finite_dtype_minimum() -> None:
    value = masked_category_logit(torch.float32)

    assert value == float(torch.finfo(torch.float32).min)
    assert torch.isfinite(torch.tensor(value))


def test_masked_categories_have_zero_probability_and_finite_log_prob() -> None:
    distribution, means, logits, log_std = _distribution(seed=0)
    mask = _mask([[0, 5], [2, 7]])
    distribution.proba_distribution(means, log_std, logits, masks={"trade_setup": mask})

    probabilities = distribution.trade_setup_probabilities()
    assert torch.all(probabilities[~mask.bool()] == 0.0)
    masked_log_prob = distribution.categorical["trade_setup"].log_prob(  # type: ignore[no-untyped-call]
        torch.tensor([1, 1])
    )
    assert torch.isfinite(masked_log_prob).all()
    assert bool((masked_log_prob <= masked_category_logit(torch.float32) / 2).all())


def test_masked_category_log_prob_is_exactly_the_sentinel_the_code_produces() -> None:
    # Decision (LEARNER-CONTRACT item 5): the masked log-prob stays the finite dtype minimum, not
    # -inf. The code produces it exactly: the masked logit is finfo.min, and log_softmax of a
    # masked index in float32 rounds back to finfo.min at this magnitude.
    distribution, means, logits, log_std = _distribution(seed=5)
    distribution.proba_distribution(
        means, log_std, logits, masks={"trade_setup": _mask([[0, 5], [2, 7]])}
    )

    masked_log_prob = distribution.categorical["trade_setup"].log_prob(  # type: ignore[no-untyped-call]
        torch.tensor([1, 1])
    )
    sentinel = torch.tensor(float(torch.finfo(torch.float32).min))
    assert torch.equal(masked_log_prob, torch.stack([sentinel, sentinel]))


def test_finite_sentinel_keeps_two_masked_ratios_at_one_where_minus_inf_gives_nan() -> None:
    finite = torch.tensor(masked_category_logit(torch.float32))
    minus_inf = torch.tensor(float("-inf"))

    assert torch.exp(finite - finite).item() == 1.0
    assert torch.isnan(torch.exp(minus_inf - minus_inf)).item()


def test_prevalidated_context_still_rejects_an_all_masked_row_on_cpu() -> None:
    distribution, means, logits, log_std = _distribution(seed=1)
    mask = _mask([[0], []])

    with masks_prevalidated(), pytest.raises(ValueError, match="allow a category"):
        distribution.proba_distribution(means, log_std, logits, masks={"trade_setup": mask})


def test_prevalidated_context_still_rejects_a_nonfinite_mask_on_cpu() -> None:
    distribution, means, logits, log_std = _distribution(seed=2)
    mask = _mask([[0, 5], [1, 2]])
    mask[1, 2] = float("nan")

    with masks_prevalidated(), pytest.raises(ValueError, match="finite"):
        distribution.proba_distribution(means, log_std, logits, masks={"trade_setup": mask})


def test_prevalidated_context_matches_checked_path_for_valid_masks() -> None:
    mask = _mask([[0, 5, 37], [2, 7]])
    checked, means, logits, log_std = _distribution(seed=3)
    checked.proba_distribution(means, log_std, logits, masks={"trade_setup": mask})
    with masks_prevalidated():
        relaxed, relaxed_means, relaxed_logits, relaxed_log_std = _distribution(seed=3)
        relaxed.proba_distribution(
            relaxed_means,
            relaxed_log_std,
            relaxed_logits,
            masks={"trade_setup": mask},
        )

    assert torch.equal(checked.trade_setup_probabilities(), relaxed.trade_setup_probabilities())


def test_checks_are_restored_after_the_prevalidated_context_exits() -> None:
    distribution, means, logits, log_std = _distribution(seed=4)
    with masks_prevalidated():
        pass

    with pytest.raises(ValueError, match="allow a category"):
        distribution.proba_distribution(
            means,
            log_std,
            logits,
            masks={"trade_setup": _mask([[], [0]])},
        )


def test_masked_category_logit_stays_finite_in_fp16() -> None:
    from learning.rl.hybrid import masked_category_logit

    logits = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float16)
    mask = torch.tensor([[True, False, True]])
    masked = logits.masked_fill(~mask, masked_category_logit(logits.dtype))
    dist = torch.distributions.Categorical(logits=masked)
    assert torch.isfinite(dist.log_prob(torch.tensor([0]))).all()  # type: ignore[no-untyped-call]
    assert torch.isfinite(dist.entropy()).all()  # type: ignore[no-untyped-call]
