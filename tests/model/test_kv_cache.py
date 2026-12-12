"""Tests of static and concatenated KV cache attention."""

import pytest
import torch
from torch import Tensor

from nano_infer.config import ModelConfig
from nano_infer.model.attention import AttentionPlan
from nano_infer.model.kv_cache import NoKVCache, StaticKVCache

pytestmark = pytest.mark.gpu


def plan(past: list[int], lengths: list[int]) -> AttentionPlan:
    """Make metadata for a packed batch on the GPU."""
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return AttentionPlan(
        torch.tensor(past, device="cuda"),
        torch.tensor(lengths, device="cuda"),
        torch.tensor(offsets, device="cuda"),
        torch.tensor([offsets[-1] - 1], device="cuda"),
        torch.arange(len(past), device="cuda"),
    )


def config() -> ModelConfig:
    """Create dimensions for a small grouped-query model."""
    return ModelConfig("test", 16, 1, 4, 2, 4, 32, 20, 1e-6, 10000, False)


def run_cache(concat: bool) -> tuple[Tensor, Tensor]:
    """Run two packed chunks with different lengths for each sequence."""
    torch.manual_seed(5)
    lengths = [7, 1, 40]
    first = [3, 1, 17]
    q = [torch.randn(n, 4, 4, device="cuda", dtype=torch.bfloat16) for n in lengths]
    k = [torch.randn(n, 2, 4, device="cuda", dtype=torch.bfloat16) for n in lengths]
    v = [torch.randn(n, 2, 4, device="cuda", dtype=torch.bfloat16) for n in lengths]
    cache = StaticKVCache(config(), torch.device("cuda"), 3, 40, concat=concat)
    results: list[tuple[Tensor, ...]] = [(), ()]
    for step in range(2):
        past = [0, 0, 0] if step == 0 else first
        sizes = first if step == 0 else [n - f for n, f in zip(lengths, first, strict=True)]
        metadata = plan(past, sizes)
        qc, kc, vc = (
            torch.cat([x[p : p + s] for x, p, s in zip(xs, past, sizes, strict=True)])
            for xs in (q, k, v)
        )
        cache.store(0, kc, vc, metadata)
        results[step] = cache.attention(qc, kc, vc, 0, metadata, "sdpa").split(sizes)
    actual = torch.cat([torch.cat((results[0][i], results[1][i])) for i in range(3)])
    full = plan([0, 0, 0], lengths)
    expected = NoKVCache().attention(torch.cat(q), torch.cat(k), torch.cat(v), 0, full, "sdpa")
    return actual, expected


def test_static_cache_equals_full_attention() -> None:
    """Cached chunked attention matches an uninterrupted causal pass."""
    actual, expected = run_cache(False)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0.008)


def test_concat_variant_equals_preallocated() -> None:
    """Concatenation and in-place caches return the same attention."""
    actual, _ = run_cache(False)
    concatenated, _ = run_cache(True)
    torch.testing.assert_close(actual, concatenated, rtol=0, atol=0)


def test_reset_clears_cache() -> None:
    """Reusing a cache after reset does not retain old context."""
    cache = StaticKVCache(config(), torch.device("cuda"), 1, 8, concat=True)
    x = torch.randn(3, 2, 4, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(3, 4, 4, device="cuda", dtype=torch.bfloat16)
    metadata = plan([0], [3])
    cache.store(0, x, x, metadata)
    cache.reset()
    y = torch.randn_like(x)
    cache.store(0, y, y, metadata)
    got = cache.attention(q, y, y, 0, metadata, "sdpa")
    expected = NoKVCache().attention(q, y, y, 0, metadata, "sdpa")
    torch.testing.assert_close(got, expected)
