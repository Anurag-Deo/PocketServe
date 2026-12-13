"""Tests of static and concatenated KV cache attention."""

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import NoKVCache, StaticKVCache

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


@pytest.mark.parametrize("concat", [False, True])
def test_reset_clears_cache(concat: bool) -> None:
    """A reset discards context even when the next decode keeps the old position."""
    from dataclasses import replace

    device = torch.device("cuda")
    cache = StaticKVCache(config(), device, 1, 8, concat=concat)
    fresh = StaticKVCache(config(), device, 1, 8, concat=concat)
    keys = torch.zeros(3, 2, 4, device=device, dtype=torch.bfloat16)
    values = torch.ones_like(keys)
    q = torch.zeros(1, 4, 4, device=device, dtype=torch.bfloat16)
    token = keys[:1]
    cache.store(0, keys, values, plan([0], [3]))
    decode = replace(plan([3], [1]), is_decode=True)
    cache.store(0, token, token, decode)
    retained = cache.attention(q, token, token, 0, decode, "sdpa")
    cache.reset()
    cache.store(0, token, token, decode)
    reset = cache.attention(q, token, token, 0, decode, "sdpa")
    fresh.store(0, token, token, decode)
    expected = fresh.attention(q, token, token, 0, decode, "sdpa")
    torch.testing.assert_close(reset, expected, rtol=0, atol=0)
    assert not torch.equal(retained, reset)
    metadata = plan([0], [3])
    cache.store(0, keys, values, metadata)
    query = q.expand(3, -1, -1)
    got = cache.attention(query, keys, values, 0, metadata, "sdpa")
    expected_prefill = NoKVCache().attention(query, keys, values, 0, metadata, "sdpa")
    torch.testing.assert_close(got, expected_prefill)


def test_concat_prefill_owns_compact_value_storage() -> None:
    """Caching a projection view must not retain the whole fused allocation."""
    cache = StaticKVCache(config(), torch.device("cuda"), 1, 8, concat=True)
    fused = torch.randn(3, 24, device="cuda", dtype=torch.bfloat16)
    key = fused[:, 8:16].reshape(3, 2, 4)
    value = fused[:, 16:24].reshape(3, 2, 4)
    cache.store(0, key, value, plan([0], [3]))
    stored = cache._dynamic[0, 0][1]
    assert stored.untyped_storage().nbytes() == stored.numel() * stored.element_size()


def test_exactly_representable_cache_indexing() -> None:
    """Independent row histories produce exact averages, without BF16 rounding noise."""
    cache = StaticKVCache(config(), torch.device("cuda"), 2, 4)
    q = torch.zeros(2, 4, 4, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(2, 2, 4, device="cuda", dtype=torch.bfloat16)
    first = torch.tensor([1, 6], device="cuda", dtype=torch.bfloat16)[:, None, None].expand_as(k)
    second = torch.tensor([3, 2], device="cuda", dtype=torch.bfloat16)[:, None, None].expand_as(k)
    cache.store(0, k, first, plan([0, 0], [1, 1]))
    metadata = plan([1, 1], [1, 1])
    cache.store(0, k, second, metadata)
    result = cache.attention(q, k, second, 0, metadata, "sdpa")
    expected = torch.tensor([2, 4], device="cuda", dtype=torch.bfloat16)[:, None, None].expand_as(q)
    torch.testing.assert_close(result.float(), expected.float(), rtol=0, atol=1e-3)


def test_decode_graph_replays_dynamic_lengths_and_rows() -> None:
    """Graph replay uses live device indices without synchronizing to the host."""
    from dataclasses import replace

    torch.manual_seed(31)
    device = torch.device("cuda")
    caches = [StaticKVCache(config(), device, 2, 8) for _ in range(2)]
    prefix_k = torch.randn(6, 2, 4, device=device, dtype=torch.bfloat16)
    prefix_v = torch.randn_like(prefix_k)
    for cache in caches:
        cache.store(0, prefix_k, prefix_v, plan([0, 0], [3, 3]))
    metadata = replace(plan([1, 2], [1, 1]), is_decode=True)
    q = torch.randn(2, 4, 4, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 4, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        caches[0].store(0, k, v, metadata)
        caches[0].attention(q, k, v, 0, metadata, "sdpa")
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.graph(graph):
            caches[0].store(0, k, v, metadata)
            result = caches[0].attention(q, k, v, 0, metadata, "sdpa")
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    for past, rows in [([1, 2], [0, 1]), ([2, 3], [1, 0])]:
        metadata.past_lens.copy_(torch.tensor(past, device=device))
        assert metadata.cache_rows is not None
        metadata.cache_rows.copy_(torch.tensor(rows, device=device))
        q.copy_(torch.randn_like(q))
        k.copy_(torch.randn_like(k))
        v.copy_(torch.randn_like(v))
        caches[1].store(0, k, v, metadata)
        expected = caches[1].attention(q, k, v, 0, metadata, "sdpa")
        graph.replay()
        torch.testing.assert_close(result, expected, rtol=0, atol=0.008)
