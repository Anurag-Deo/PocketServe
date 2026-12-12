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


def store_paged_reference(
    kv_pool: Tensor, layer: int, k: Tensor, v: Tensor, slot_mapping: Tensor
) -> None:
    """Write paged keys and values with PyTorch indexing for comparison."""
    shape = (-1, k.shape[1], k.shape[2])
    valid = slot_mapping >= 0
    kv_pool[layer, 0].view(shape)[slot_mapping[valid]] = k[valid]
    kv_pool[layer, 1].view(shape)[slot_mapping[valid]] = v[valid]


def store_paged(kv_pool: Tensor, layer: int, k: Tensor, v: Tensor, slot_mapping: Tensor) -> None:
    """Store each packed token's K and V at its physical flat slot."""
    if kv_pool.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported paged KV dtype: {kv_pool.dtype}")
    if k.shape[0] == 0:
        return
    width = k.shape[1] * k.shape[2]
    plane_size = kv_pool.shape[2] * kv_pool.shape[3] * width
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
