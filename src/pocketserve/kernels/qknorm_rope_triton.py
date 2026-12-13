"""Fuse query/key RMSNorm and RoPE with one program per token and head.

Block size is the next power of two of head dimension. CUDA-event measurements
on the RTX 5070 Laptop favored 8 warps at one token, 1 warp at 512 tokens,
among 1, 4 and 8 warps.
"""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _qk_rope_kernel(
    q,
    k,
    qw,
    kw,
    positions,
    out_q,
    out_k,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    qh: tl.constexpr,
    kh: tl.constexpr,
    dim: tl.constexpr,
    has_qw: tl.constexpr,
    has_kw: tl.constexpr,
    log_theta: tl.constexpr,
    eps: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, block)
    mask = col < dim
    half = dim // 2
    partner = tl.where(col < half, col + half, col - half)
    if head < qh:
        ptr = q + row * qs0 + head * qs1
        out = out_q + (row * qh + head) * dim
        weight = qw
        has_weight = has_qw
    else:
        ptr = k + row * ks0 + (head - qh) * ks1
        out = out_k + (row * kh + head - qh) * dim
        weight = kw
        has_weight = has_kw
    values = tl.load(ptr + col, mask=mask, other=0).to(tl.float32)
    other = tl.load(ptr + partner, mask=mask, other=0).to(tl.float32)
    if has_weight:
        inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / dim + eps)
        values = (values * inv_rms).to(ptr.dtype.element_ty).to(tl.float32)
        other = (other * inv_rms).to(ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(weight + col, mask=mask, other=0).to(tl.float32)
        wp = tl.load(weight + partner, mask=mask, other=0).to(tl.float32)
        values = (values * w).to(ptr.dtype.element_ty).to(tl.float32)
        other = (other * wp).to(ptr.dtype.element_ty).to(tl.float32)
    position = tl.load(positions + row).to(tl.float32)
    freq = tl.exp(-log_theta * (2.0 * (col % half) / dim))
    angle = position * freq
    cosine = tl.cos(angle).to(ptr.dtype.element_ty).to(tl.float32)
    sine = tl.sin(angle).to(ptr.dtype.element_ty).to(tl.float32)
    a = (values * cosine).to(ptr.dtype.element_ty).to(tl.float32)
    b = (other * sine).to(ptr.dtype.element_ty).to(tl.float32)
    result = tl.where(col < half, a - b, a + b)
    tl.store(out + col, result, mask=mask)


def qknorm_rope_fused(
    q: Tensor,
    k: Tensor,
    q_norm_weight: Tensor | None,
    k_norm_weight: Tensor | None,
    positions: Tensor,
    theta: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Normalize each head when its weight is present, then apply rotary embedding."""
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("expected q [T, q_heads, dim] and k [T, kv_heads, dim]")
    dim = q.shape[2]
    if dim == 0 or dim % 2 or q.stride(2) != 1 or k.stride(2) != 1:
        raise ValueError("head dimension must be even, nonzero and contiguous")
    if positions.shape != q.shape[:1] or positions.stride(0) != 1:
        raise ValueError("positions must be contiguous with shape [T]")
    for weight in (q_norm_weight, k_norm_weight):
        if weight is not None and (weight.shape != (dim,) or weight.stride(0) != 1):
            raise ValueError("norm weights must be contiguous with shape [head_dim]")
    out_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    out_k = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    if q.shape[0]:
        _qk_rope_kernel[(q.shape[0], q.shape[1] + k.shape[1])](
            q,
            k,
            q if q_norm_weight is None else q_norm_weight,
            k if k_norm_weight is None else k_norm_weight,
            positions,
            out_q,
            out_k,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            q.shape[1],
            k.shape[1],
            dim,
            q_norm_weight is not None,
            k_norm_weight is not None,
            math.log(theta),
            eps,
            triton.next_power_of_2(dim),
            num_warps=8 if q.shape[0] == 1 else 1,  # pyright: ignore[reportCallIssue]
            enable_fp_fusion=False,  # pyright: ignore[reportCallIssue]
        )
    return out_q, out_k
