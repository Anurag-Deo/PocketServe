"""Triton matrix multiplication with packed groupwise INT4 weights."""

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from pocketserve.quant.pack_int4 import PackedInt4


@triton.jit
def _decode_split(
    X,
    W,
    S,
    Z,
    A,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    HAS_A: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    ns = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    words = split * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
    lanes = tl.arange(0, 8)
    ks = tl.reshape(words[:, None] * 8 + lanes[None, :], (BLOCK_K,))
    packed = tl.load(
        W + ns[:, None] * (K // 8) + words[None, :],
        (ns[:, None] < N) & (words[None, :] < K // 8),
        0,
    )
    q = tl.reshape((packed[:, :, None] >> (lanes[None, None, :] * 4)) & 15, (BLOCK_N, BLOCK_K))
    groups = ks // G
    scales = tl.load(
        S + ns[:, None] * (K // G) + groups[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
    ).to(tl.float32)
    zeros = tl.load(
        Z + ns[:, None] * (K // G) + groups[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
    ).to(tl.float32)
    w = (q.to(tl.float32) - zeros) * scales
    x = tl.load(X + ks, ks < K, 0).to(tl.float32)
    if HAS_A:
        a = tl.load(A + ks, ks < K, 0).to(tl.float32)
        x *= a
    else:
        w = w.to(tl.bfloat16).to(tl.float32)
    partial = tl.sum(w * x[None, :], axis=1)
    tl.store(P + split * N + ns, partial, ns < N)


@triton.jit
def _reduce_splits(
    P, Y, N: tl.constexpr, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr
):
    ns = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    splits = tl.arange(0, BLOCK_S)
    parts = tl.load(
        P + splits[:, None] * N + ns[None, :], (splits[:, None] < SPLITS) & (ns[None, :] < N), 0
    )
    tl.store(Y + ns, tl.sum(parts, axis=0), ns < N)


@triton.jit
def _tiled_matmul(
    X,
    W,
    S,
    Z,
    A,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    HAS_A: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, 8)
    word_offsets = tl.arange(0, BK // 8)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        words = start // 8 + word_offsets
        ks = tl.reshape(words[:, None] * 8 + lanes[None, :], (BK,))
        packed = tl.load(
            W + ns[:, None] * (K // 8) + words[None, :],
            (ns[:, None] < N) & (words[None, :] < K // 8),
            0,
        )
        q = tl.reshape((packed[:, :, None] >> (lanes[None, None, :] * 4)) & 15, (BN, BK))
        groups = ks // G
        scales = tl.load(
            S + ns[:, None] * (K // G) + groups[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
        ).to(tl.float32)
        zeros = tl.load(
            Z + ns[:, None] * (K // G) + groups[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
        ).to(tl.float32)
        w = (q.to(tl.float32) - zeros) * scales
        x = tl.load(X + ms[:, None] * K + ks[None, :], (ms[:, None] < M) & (ks[None, :] < K), 0)
        if HAS_A:
            a = tl.load(A + ks, ks < K, 0).to(tl.float32)
            x = x.to(tl.float32) * a[None, :]
            # BF16 would round the scaled activations before accumulation.
            acc += tl.dot(x, tl.trans(w), input_precision="tf32x3")
        else:
            acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
    tl.store(Y + ms[:, None] * N + ns[None, :], acc, (ms[:, None] < M) & (ns[None, :] < N))


def int4_matmul(x: Tensor, weight: PackedInt4) -> Tensor:
    """Multiply BF16 activations by packed weights with FP32 accumulation."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("x must be a two-dimensional CUDA BF16 tensor")
    n, k = weight.shape
    if x.shape[1] != k or x.device != weight.packed.device:
        raise ValueError("input and packed weight dimensions and devices must match")
    m = x.shape[0]
    if m < 1:
        raise ValueError("int4_matmul requires at least one row")
    x = x.contiguous()
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    scale = weight.activation_scale if weight.activation_scale is not None else weight.scales
    if m == 1:
        block_k = 256
        splits = triton.cdiv(k, block_k)
        partial = torch.empty((splits, n), device=x.device, dtype=torch.float32)
        cast(Any, _decode_split)[(triton.cdiv(n, 16), splits)](
            x,
            weight.packed,
            weight.scales,
            weight.zero_points,
            scale,
            partial,
            n,
            k,
            weight.group_size,
            weight.activation_scale is not None,
            splits,
            16,
            block_k,
        )
        cast(Any, _reduce_splits)[(triton.cdiv(n, 128),)](
            partial, out, n, splits, 128, triton.next_power_of_2(splits)
        )
    else:
        cast(Any, _tiled_matmul)[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
            x,
            weight.packed,
            weight.scales,
            weight.zero_points,
            scale,
            out,
            m,
            n,
            k,
            weight.group_size,
            weight.activation_scale is not None,
            16,
            32,
            64,
        )
    return out
