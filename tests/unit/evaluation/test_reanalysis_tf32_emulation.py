from __future__ import annotations

import pytest
import torch

from evaluation.reanalysis.checkpoint_reanalysis import _round_to_tf32


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0 + 2.0**-11, 1.0),  # halfway between two TF32 values: ties to even
        (1.0 + 2.0**-10, 1.0 + 2.0**-10),  # already representable
        (1.0 + 0.001, 1.0 + 2.0**-10),  # nearest TF32 value
        (-1.0 - 0.001, -(1.0 + 2.0**-10)),
    ],
)
def test_round_to_tf32_keeps_ten_mantissa_bits(value: float, expected: float) -> None:
    rounded = _round_to_tf32(torch.tensor([value], dtype=torch.float32))

    assert rounded.dtype == torch.float32
    assert rounded.item() == pytest.approx(expected, abs=0.0)


def test_round_to_tf32_leaves_non_float32_tensors_unchanged() -> None:
    values = torch.tensor([1.0 + 0.001], dtype=torch.float64)

    assert torch.equal(_round_to_tf32(values), values)
