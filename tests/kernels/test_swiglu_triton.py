"""Correctness tests for the fused SwiGLU activation."""

import pytest
import torch
import torch.nn.functional as F

from pocketserve.kernels.swiglu_triton import swiglu_fused

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rows", [1, 7, 512])
def test_matches_reference(rows: int) -> None:
    """The gate and up halves produce the eager SwiGLU result."""
    torch.manual_seed(122)
    gate_up = torch.randn(rows, 12288, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.chunk(2, dim=-1)
    expected = F.silu(gate) * up
    actual = swiglu_fused(gate_up)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert (actual.float() - expected.float()).abs().max() / expected.float().abs().max() < 0.02


def test_large_values_do_not_overflow() -> None:
    """A large negative gate does not produce an invalid sigmoid result."""
    gate_up = torch.randn(7, 12288, device="cuda", dtype=torch.bfloat16) * 1e3
    gate, up = gate_up.chunk(2, dim=-1)
    expected = F.silu(gate) * up
    actual = swiglu_fused(gate_up)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=1.0)
