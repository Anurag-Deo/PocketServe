"""Correctness tests for fused query/key normalization and rotary embedding."""

import pytest
import torch
from torch import Tensor

from pocketserve.kernels.qknorm_rope_triton import qknorm_rope_fused

pytestmark = pytest.mark.gpu


def _reference(
    x: Tensor, weight: Tensor | None, positions: Tensor, theta: float, eps: float
) -> Tensor:
    f = x.float()
    if weight is not None:
        f = (f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight
    else:
        f = x
    dim = x.shape[-1]
    inv_freq = theta ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions.float()[:, None, None] * inv_freq[None, None, :]
    first, second = f.chunk(2, dim=-1)
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def _check(rows: int, positions: Tensor, weights: bool, scale: float = 1) -> None:
    torch.manual_seed(121)
    q = torch.randn(rows, 16, 128, device="cuda", dtype=torch.bfloat16) * scale
    k = torch.randn(rows, 8, 128, device="cuda", dtype=torch.bfloat16) * scale
    qw = torch.randn(128, device="cuda", dtype=torch.bfloat16) if weights else None
    kw = torch.randn(128, device="cuda", dtype=torch.bfloat16) if weights else None
    expected_q = _reference(q, qw, positions, 1_000_000.0, 1e-6)
    expected_k = _reference(k, kw, positions, 1_000_000.0, 1e-6)
    actual_q, actual_k = qknorm_rope_fused(q, k, qw, kw, positions, 1_000_000.0, 1e-6)
    torch.testing.assert_close(actual_q, expected_q, rtol=0.02, atol=0.02)
    torch.testing.assert_close(actual_k, expected_k, rtol=0.02, atol=0.02)
    assert (
        actual_q.float() - expected_q.float()
    ).abs().max() / expected_q.float().abs().max() < 0.02
    assert (
        actual_k.float() - expected_k.float()
    ).abs().max() / expected_k.float().abs().max() < 0.02


@pytest.mark.parametrize("rows", [1, 7, 512])
def test_matches_reference(rows: int) -> None:
    """Each query and key head is normalized and rotated independently."""
    _check(rows, torch.arange(rows, device="cuda"), True)


def test_matches_reference_at_long_positions() -> None:
    """Rotary angles retain precision at large context positions."""
    _check(4, torch.tensor([0, 1, 4095, 8191], device="cuda"), True)


def test_without_norm_weights() -> None:
    """Missing norm weights bypass normalization while still applying RoPE."""
    _check(4, torch.tensor([0, 1, 4095, 8191], device="cuda"), False)


@pytest.mark.parametrize("normalize_query", [False, True])
def test_only_one_norm_weight(normalize_query: bool) -> None:
    """Query and key norm weights are optional independently."""
    q = torch.randn(4, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 8, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    qw, kw = (weight, None) if normalize_query else (None, weight)
    positions = torch.tensor([0, 1, 4095, 8191], device="cuda")
    actual_q, actual_k = qknorm_rope_fused(q, k, qw, kw, positions, 1_000_000.0, 1e-6)
    torch.testing.assert_close(
        actual_q, _reference(q, qw, positions, 1_000_000.0, 1e-6), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        actual_k, _reference(k, kw, positions, 1_000_000.0, 1e-6), rtol=0.02, atol=0.02
    )


def test_large_values_do_not_overflow() -> None:
    """Large inputs do not overflow the variance accumulation."""
    _check(7, torch.arange(7, device="cuda"), True, 1e3)
