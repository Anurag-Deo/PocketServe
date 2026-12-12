"""Split-KV paged decode attention and numerically stable reduction."""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _decode_partials(
    q,
    keys,
    values,
    tables,
    lengths,
    partial,
    stats,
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
    LENGTH_STRIDE: tl.constexpr,
    SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    BD: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    dim = tl.arange(0, BD)
    pos = split * CHUNK + tl.arange(0, CHUNK)
    length = tl.load(lengths + seq * LENGTH_STRIDE)
    valid = pos < length
    block = tl.load(
        tables + seq * TABLE_STRIDE_0 + (pos // BS) * TABLE_STRIDE_1, mask=valid, other=0
    )
    kv_head = head // (QH // KH)
    offsets = ((block * BS + pos % BS) * KH + kv_head)[:, None] * D + dim[None, :]
    query = tl.load(q + seq * QS0 + head * QS1 + dim * QS2, dim < D, 0).to(tl.float32)
    key = tl.load(keys + offsets, valid[:, None] & (dim[None, :] < D), 0.0).to(tl.float32)
    value = tl.load(values + offsets, valid[:, None] & (dim[None, :] < D), 0.0).to(tl.float32)
    if SCALED:
        scale_offsets = (block * BS + pos % BS) * KH + kv_head
        key *= tl.load(key_scales + scale_offsets, valid, 0)[:, None].to(tl.float32)
        value *= tl.load(value_scales + scale_offsets, valid, 0)[:, None].to(tl.float32)
    score = tl.sum(key * query[None, :], axis=1) * (1.0 / tl.sqrt(float(D)))
    score = tl.where(valid, score, float("-inf"))
    maximum = tl.max(score, axis=0)
    safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
    weights = tl.exp(score - safe_max)
    denominator = tl.sum(weights, axis=0)
    numerator = tl.sum(value * weights[:, None], axis=0)
    index = (seq * QH + head) * SPLITS + split
    tl.store(partial + index * D + dim, numerator, dim < D)
    tl.store(stats + index * 2, maximum)
    tl.store(stats + index * 2 + 1, denominator)


@triton.jit
def _decode_reduce(
    partial,
    stats,
    output,
    QH: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BSPLITS: tl.constexpr,
    BD: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.arange(0, BSPLITS)
    dim = tl.arange(0, BD)
    index = (seq * QH + head) * SPLITS + split
    maxima = tl.load(stats + index * 2, split < SPLITS, float("-inf"))
    denominator = tl.load(stats + index * 2 + 1, split < SPLITS, 0.0)
    maximum = tl.max(maxima, axis=0)
    safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
    factor = tl.exp(maxima - safe_max)
    denom = tl.sum(denominator * factor, axis=0)
    numerator = tl.load(
        partial + index[:, None] * D + dim[None, :],
        (split[:, None] < SPLITS) & (dim[None, :] < D),
        0.0,
    )
    result = tl.sum(numerator * factor[:, None], axis=0) / tl.where(denom > 0, denom, 1.0)  # type: ignore[reportOperatorIssue]
    tl.store(output + (seq * QH + head) * D + dim, result, dim < D)


def _attention_reference(
    q: Tensor, keys: Tensor, values: Tensor, table: Tensor, length: int
) -> Tensor:
    if length == 0:
        return torch.zeros_like(q)
    block_size = keys.shape[1]
    blocks = table[: (length + block_size - 1) // block_size].long()
    repeats = q.shape[0] // keys.shape[2]
    k = keys[blocks].flatten(0, 1)[:length].float().repeat_interleave(repeats, dim=1)
    v = values[blocks].flatten(0, 1)[:length].float().repeat_interleave(repeats, dim=1)
    logits = torch.einsum("hd,lhd->hl", q.float(), k) / math.sqrt(q.shape[-1])
    return torch.einsum("hl,lhd->hd", logits.softmax(dim=-1), v).to(q.dtype)


def paged_decode_attention_reference(
    q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, seq_lens: Tensor
) -> Tensor:
    """Compute paged decode attention with PyTorch for comparison."""
    if q.shape[0] == 0:
        return torch.empty_like(q)
    return torch.stack(
        [
            _attention_reference(q[i], k_cache, v_cache, block_tables[i], length)
            for i, length in enumerate(seq_lens.tolist())
        ]
    )


def paged_decode_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    key_scales: Tensor | None = None,
    value_scales: Tensor | None = None,
) -> Tensor:
    """Attend each query to its sequence's paged KV history, including empty rows."""
    batch, q_heads, dim = q.shape
    _, block_size, kv_heads, _ = k_cache.shape
    if k_cache.dtype in (torch.int8, torch.float8_e4m3fn) and (
        key_scales is None or value_scales is None
    ):
        raise ValueError("eight-bit paged KV requires key and value scales")
    if q_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if batch == 0:
        return output
    chunk = 128
    splits = max(1, math.ceil(block_tables.shape[1] * block_size / chunk))
    partial = torch.empty((batch, q_heads, splits, dim), device=q.device, dtype=torch.float32)
    stats = torch.empty((batch, q_heads, splits, 2), device=q.device, dtype=torch.float32)
    _decode_partials[(batch, q_heads, splits)](
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        partial,
        stats,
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
        seq_lens.stride(0),
        splits,
        chunk,
        triton.next_power_of_2(dim),
        num_warps=4,  # type: ignore[call-arg]
    )
    _decode_reduce[(batch, q_heads)](
        partial,
        stats,
        output,
        q_heads,
        dim,
        splits,
        triton.next_power_of_2(splits),
        triton.next_power_of_2(dim),
        num_warps=4,  # type: ignore[call-arg]
    )
    return output
