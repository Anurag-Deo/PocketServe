"""Write packed keys and values into a paged KV pool."""

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _store_kernel(
    pool,
    keys,
    values,
    slots,
    WIDTH: tl.constexpr,
    D: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    LAYER_SIZE: tl.constexpr,
    PLANE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    slot = tl.load(slots + token * SLOT_STRIDE)
    key = tl.load(
        keys + token * KS0 + (offsets // D) * KS1 + (offsets % D) * KS2, offsets < WIDTH, 0
    )
    value = tl.load(
        values + token * VS0 + (offsets // D) * VS1 + (offsets % D) * VS2, offsets < WIDTH, 0
    )
    base = pool + LAYER_SIZE + slot * WIDTH + offsets
    tl.store(base, key, (offsets < WIDTH) & (slot >= 0))
    tl.store(base + PLANE_SIZE, value, (offsets < WIDTH) & (slot >= 0))


@triton.jit
def _store_quantized_kernel(
    pool,
    scales,
    keys,
    values,
    slots,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    LAYER_SIZE: tl.constexpr,
    PLANE_SIZE: tl.constexpr,
    SCALE_LAYER_SIZE: tl.constexpr,
    SCALE_PLANE_SIZE: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, BLOCK)
    slot = tl.load(slots + token * SLOT_STRIDE)
    key = tl.load(keys + token * KS0 + head * KS1 + dim * KS2, dim < D, 0).to(tl.float32)
    value = tl.load(values + token * VS0 + head * VS1 + dim * VS2, dim < D, 0).to(tl.float32)
    # Use the stored FP16 scale for quantisation as well as reconstruction.
    limit = 448.0 if FP8 else 127.0
    ks = tl.maximum(tl.max(tl.abs(key), 0) / limit, 2.0**-24).to(tl.float16).to(tl.float32)  # type: ignore[reportOperatorIssue]
    vs = tl.maximum(tl.max(tl.abs(value), 0) / limit, 2.0**-24).to(tl.float16).to(tl.float32)  # type: ignore[reportOperatorIssue]
    if FP8:
        # Rounding the FP16 scale down must not convert an endpoint to FP8 NaN.
        kq = tl.minimum(tl.maximum(key / ks, -limit), limit)
        vq = tl.minimum(tl.maximum(value / vs, -limit), limit)
    else:
        kq = tl.minimum(tl.floor(tl.abs(key / ks) + 0.5), limit) * tl.where(key < 0, -1.0, 1.0)
        vq = tl.minimum(tl.floor(tl.abs(value / vs) + 0.5), limit) * tl.where(value < 0, -1.0, 1.0)
    base = pool + LAYER_SIZE + (slot * HEADS + head) * D + dim
    scale = scales + SCALE_LAYER_SIZE + slot * HEADS + head
    tl.store(base, kq, (slot >= 0) & (dim < D))
    tl.store(base + PLANE_SIZE, vq, (slot >= 0) & (dim < D))
    tl.store(scale, ks, slot >= 0)
    tl.store(scale + SCALE_PLANE_SIZE, vs, slot >= 0)


def store_paged_reference(
    kv_pool: Tensor, layer: int, k: Tensor, v: Tensor, slot_mapping: Tensor
) -> None:
    """Write paged keys and values with PyTorch indexing for comparison."""
    shape = (-1, k.shape[1], k.shape[2])
    valid = slot_mapping >= 0
    kv_pool[layer, 0].view(shape)[slot_mapping[valid]] = k[valid]
    kv_pool[layer, 1].view(shape)[slot_mapping[valid]] = v[valid]


def store_paged(
    kv_pool: Tensor,
    layer: int,
    k: Tensor,
    v: Tensor,
    slot_mapping: Tensor,
    scales: Tensor | None = None,
) -> None:
    """Store packed K and V, with per-token-head scales for eight-bit storage."""
    if kv_pool.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.int8,
    ):
        raise ValueError(f"unsupported paged KV dtype: {kv_pool.dtype}")
    if kv_pool.dtype in (torch.int8, torch.float8_e4m3fn) and scales is None:
        raise ValueError("eight-bit paged KV requires per-token-head scales")
    if k.shape[0] == 0:
        return
    width = k.shape[1] * k.shape[2]
    plane_size = kv_pool.shape[2] * kv_pool.shape[3] * width
    if kv_pool.dtype in (torch.int8, torch.float8_e4m3fn):
        scale_plane = kv_pool.shape[2] * kv_pool.shape[3] * k.shape[1]
        cast(Any, _store_quantized_kernel)[(k.shape[0], k.shape[1])](
            kv_pool,
            scales,
            k,
            v,
            slot_mapping,
            k.shape[1],
            k.shape[2],
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            slot_mapping.stride(0),
            layer * 2 * plane_size,
            plane_size,
            layer * 2 * scale_plane,
            scale_plane,
            kv_pool.dtype == torch.float8_e4m3fn,
            triton.next_power_of_2(k.shape[2]),
        )
        return
    cast(Any, _store_kernel)[(k.shape[0],)](
        kv_pool,
        k,
        v,
        slot_mapping,
        width,
        k.shape[2],
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        slot_mapping.stride(0),
        layer * 2 * plane_size,
        plane_size,
        triton.next_power_of_2(width),
    )
