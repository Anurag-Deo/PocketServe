"""Numerical tests of the reference Qwen layers."""

import pytest
import torch
import torch.nn.functional as F

from pocketserve.model.layers import qk_norm_rope, rms_norm, swiglu

pytestmark = pytest.mark.gpu


def test_qk_norm_rope_matches_manual_computation() -> None:
    """Normalize and rotate each head using its absolute token position."""
    torch.manual_seed(3)
    q = torch.randn(4, 3, 16, device="cuda")
    k = torch.randn(4, 2, 16, device="cuda")
    qw = torch.randn(16, device="cuda")
    kw = torch.randn(16, device="cuda")
    positions = torch.tensor([0, 1, 1500, 4000], device="cuda")
    actual = qk_norm_rope(q, k, qw, kw, positions, 1_000_000.0, 1e-6)
    for tensor, weight, result in zip((q, k), (qw, kw), actual, strict=True):
        x = tensor.double()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.double()
        frequency = 1 / (
            1_000_000.0 ** (torch.arange(0, 16, 2, device="cuda", dtype=torch.float64) / 16)
        )
        angles = positions.double()[:, None] * frequency
        angles = torch.cat((angles, angles), dim=-1)[:, None, :]
        rotated = torch.cat((-x[..., 8:], x[..., :8]), dim=-1)
        expected = x * angles.cos() + rotated * angles.sin()
        assert (result.double() - expected).abs().max().item() < 1e-4


def test_rms_norm_matches_manual() -> None:
    """RMS normalization uses per-token mean square."""
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
    w = torch.tensor([1.0, 2.0], device="cuda")
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
    torch.testing.assert_close(rms_norm(x, w, 1e-6), expected)


def test_swiglu_matches_manual() -> None:
    """The first projection half gates the second."""
    x = torch.randn(7, 12, device="cuda")
    torch.testing.assert_close(swiglu(x), F.silu(x[:, :6]) * x[:, 6:])
