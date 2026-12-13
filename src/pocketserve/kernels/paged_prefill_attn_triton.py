"""Causal prefill attention over a paged KV cache."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from pocketserve.kernels.paged_attn_triton import _attention_reference


@triton.jit
def _prefill_kernel(
    q,
    keys,
    values,
    tables,
    past_lens,
    cu_seqlens,
    output,
    key_scales,
    value_scales,
    SCALED: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    BS: tl.constexpr,
    TABLE_STRIDE_0: tl.constexpr,
    TABLE_STRIDE_1: tl.constexpr,
    PAST_STRIDE: tl.constexpr,
    CU_STRIDE: tl.constexpr,
    NUM_SEQS: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
):
    query_index = tl.program_id(0)
    head = tl.program_id(1)
    lo = 0
    hi = NUM_SEQS
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(cu_seqlens + (mid + 1) * CU_STRIDE)
        if end <= query_index:
            lo = mid + 1
        else:
            hi = mid
    seq = lo
    start = tl.load(cu_seqlens + seq * CU_STRIDE)
    past = tl.load(past_lens + seq * PAST_STRIDE)
    limit = past + query_index - start + 1
    dim = tl.arange(0, BD)
    query = tl.load(q + query_index * QS0 + head * QS1 + dim * QS2, dim < D, 0).to(tl.float32)
    kv_head = head // (QH // KH)
    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    numerator = tl.full((BD,), 0.0, tl.float32)
    for begin in range(0, limit, BK):
        pos = begin + tl.arange(0, BK)
        valid = pos < limit
        block = tl.load(tables + seq * TABLE_STRIDE_0 + (pos // BS) * TABLE_STRIDE_1, valid, 0)
        offsets = ((block * BS + pos % BS) * KH + kv_head)[:, None] * D + dim[None, :]
        key = tl.load(keys + offsets, valid[:, None] & (dim[None, :] < D), 0.0).to(tl.float32)
        value = tl.load(values + offsets, valid[:, None] & (dim[None, :] < D), 0.0).to(tl.float32)
        if SCALED:
            scale_offsets = (block * BS + pos % BS) * KH + kv_head
            key *= tl.load(key_scales + scale_offsets, valid, 0)[:, None].to(tl.float32)
            value *= tl.load(value_scales + scale_offsets, valid, 0)[:, None].to(tl.float32)
        score = tl.sum(key * query[None, :], axis=1) * (1.0 / tl.sqrt(float(D)))
        score = tl.where(valid, score, float("-inf"))
        new_max = tl.maximum(maximum, tl.max(score, axis=0))
        alpha = tl.exp(maximum - new_max)
        weights = tl.exp(score - new_max)
        numerator = numerator * alpha + tl.sum(value * weights[:, None], axis=0)
        denominator = denominator * alpha + tl.sum(weights, axis=0)
        maximum = new_max
    tl.store(output + (query_index * QH + head) * D + dim, numerator / denominator, dim < D)


def paged_prefill_attention_reference(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    past_lens: Tensor,
    cu_seqlens: Tensor,
) -> Tensor:
    """Compute paged causal prefill attention with PyTorch for comparison."""
    output = torch.empty_like(q)
    offsets = cu_seqlens.tolist()
    for seq, past in enumerate(past_lens.tolist()):
        start, end = offsets[seq : seq + 2]
        for position in range(end - start):
            output[start + position] = _attention_reference(
                q[start + position], k_cache, v_cache, block_tables[seq], past + position + 1
            )
    return output


def paged_prefill_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    past_lens: Tensor,
    cu_seqlens: Tensor,
    key_scales: Tensor | None = None,
    value_scales: Tensor | None = None,
) -> Tensor:
    """Attend each packed query to the past and its causal prefix in this chunk."""
    tokens, q_heads, dim = q.shape
    _, block_size, kv_heads, _ = k_cache.shape
    if k_cache.dtype in (torch.int8, torch.float8_e4m3fn) and (
        key_scales is None or value_scales is None
    ):
        raise ValueError("eight-bit paged KV requires key and value scales")
    if q_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if tokens:
        _prefill_kernel[(tokens, q_heads)](
            q,
            k_cache,
            v_cache,
            block_tables,
            past_lens,
            cu_seqlens,
            output,
            key_scales,
            value_scales,
            key_scales is not None,
            q_heads,
            kv_heads,
            dim,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            block_size,
            block_tables.stride(0),
            block_tables.stride(1),
            past_lens.stride(0),
            cu_seqlens.stride(0),
            block_tables.shape[0],
            triton.next_power_of_2(dim),
            32,
            num_warps=4,  # type: ignore[call-arg]
        )
    return output
