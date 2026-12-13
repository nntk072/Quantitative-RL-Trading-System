"""Hardware-guarded CUDA and ROCm parity and precision tests."""

from __future__ import annotations

import pytest
import torch


def _assert_linear_parity(device: torch.device) -> None:
    """Verify CPU vs accelerator forward and gradient parity across supported precisions."""
    torch.manual_seed(7)
    layer_cpu = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.LayerNorm(32),
        torch.nn.GELU(),
        torch.nn.Linear(32, 4),
    )
    x_cpu = torch.randn(8, 16, dtype=torch.float32)
    y_cpu = layer_cpu(x_cpu)
    y_cpu.sum().backward()

    layer_dev = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.LayerNorm(32),
        torch.nn.GELU(),
        torch.nn.Linear(32, 4),
    ).to(device)
    layer_dev.load_state_dict(layer_cpu.state_dict())
    x_dev = x_cpu.to(device)
    y_dev = layer_dev(x_dev)
    y_dev.sum().backward()
    torch.cuda.synchronize()

    assert torch.allclose(y_cpu, y_dev.cpu(), rtol=1e-4, atol=1e-5)
    for p_cpu, p_dev in zip(layer_cpu.parameters(), layer_dev.parameters(), strict=True):
        assert p_dev.grad is not None and torch.isfinite(p_dev.grad).all()
        assert p_cpu.grad is not None
        assert torch.allclose(p_cpu.grad, p_dev.grad.cpu(), rtol=1e-4, atol=1e-5)

    for dtype, rtol, atol in ((torch.float16, 2e-2, 2e-2), (torch.bfloat16, 5e-2, 5e-2)):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        with torch.autocast(device_type="cuda", dtype=dtype):
            out = layer_dev(x_dev)
        assert torch.isfinite(out).all()
        assert torch.allclose(y_cpu, out.float().cpu(), rtol=rtol, atol=atol)


@pytest.mark.gpu
def test_cuda_device_parity_and_precision() -> None:
    """Validate actual CUDA forward, gradient, and mixed-precision parity against CPU."""
    if not torch.cuda.is_available() or getattr(torch.version, "cuda", None) is None:
        pytest.skip("CUDA device is unavailable")
    _assert_linear_parity(torch.device("cuda:0"))


@pytest.mark.gpu
def test_rocm_device_parity_and_precision() -> None:
    """Validate actual ROCm/HIP forward, gradient, and precision parity against CPU."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        pytest.skip("ROCm/HIP device is unavailable")
    _assert_linear_parity(torch.device("cuda:0"))
