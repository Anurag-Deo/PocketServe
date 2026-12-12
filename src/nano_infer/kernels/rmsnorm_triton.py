"""Fused residual RMSNorm, one program per token; block is next power of two.

On the RTX 5070 Laptop, 8 warps at one token and 4 at 512 were fastest
among 1, 4 and 8 warps in CUDA-event measurements.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _add_rmsnorm_kernel(
    x,
    residual,
    weight,
    output,
    x_stride: tl.constexpr,
    r_stride: tl.constexpr,
    out_stride: tl.constexpr,
    n: tl.constexpr,
    eps: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    mask = col < n
    xv = tl.load(x + row * x_stride + col, mask=mask, other=0).to(tl.float32)
    rv = tl.load(residual + row * r_stride + col, mask=mask, other=0).to(tl.float32)
    added = (xv + rv).to(residual.dtype.element_ty)
    tl.store(residual + row * r_stride + col, added, mask=mask)
    f = added.to(tl.float32)
    variance = tl.sum(f * f, axis=0) / n
    norm = (f * tl.rsqrt(variance + eps)).to(x.dtype.element_ty).to(tl.float32)
    w = tl.load(weight + col, mask=mask, other=0).to(tl.float32)
    tl.store(output + row * out_stride + col, norm * w, mask=mask)


def fused_add_rmsnorm(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Add into residual in place and return its RMS-normalized activation."""
    if x.ndim != 2 or x.shape != residual.shape or weight.shape != x.shape[-1:]:
        raise ValueError("expected x and residual [T, hidden] and weight [hidden]")
    if x.stride(-1) != 1 or residual.stride(-1) != 1 or weight.stride(0) != 1:
        raise ValueError("the hidden dimensions must be contiguous")
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.shape[0]:
        _add_rmsnorm_kernel[(x.shape[0],)](
            x,
            residual,
            weight,
            output,
            x.stride(0),
            residual.stride(0),
            output.stride(0),
            x.shape[1],
            eps,
            triton.next_power_of_2(x.shape[1]),
            num_warps=8 if x.shape[0] == 1 else 4,  # pyright: ignore[reportCallIssue]
        )
    return output, residual
