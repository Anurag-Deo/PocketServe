"""Correctness tests for fused residual addition and RMSNorm."""

import pytest
import torch
from torch import Tensor

from pocketserve.kernels.rmsnorm_triton import fused_add_rmsnorm

pytestmark = pytest.mark.gpu


def _reference(x: Tensor, residual: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    added = (x + residual).to(x.dtype)
    f = added.float()
    norm = f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + eps)
    return norm.to(x.dtype) * weight, added


@pytest.mark.parametrize("rows", [1, 7, 512])
def test_matches_reference(rows: int) -> None:
    """The norm and updated residual match eager BF16 arithmetic."""
    torch.manual_seed(120)
    x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
    expected, expected_residual = _reference(x, residual, weight, 1e-6)
    actual, new_residual = fused_add_rmsnorm(x, residual, weight, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert (actual.float() - expected.float()).abs().max() / expected.float().abs().max() < 0.02
    torch.testing.assert_close(new_residual, expected_residual, rtol=0, atol=0)
    assert new_residual.data_ptr() == residual.data_ptr()


def test_large_values_do_not_overflow() -> None:
    """The variance is accumulated in float32 even for large activations."""
    x = torch.randn(7, 2048, device="cuda", dtype=torch.bfloat16) * 1e3
    residual = torch.randn_like(x) * 1e3
    weight = torch.ones(2048, device="cuda", dtype=torch.bfloat16)
    expected, _ = _reference(x, residual, weight, 1e-6)
    actual, _ = fused_add_rmsnorm(x, residual, weight, 1e-6)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
