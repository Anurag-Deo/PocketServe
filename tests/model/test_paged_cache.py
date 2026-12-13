"""Integration tests for the paged KV cache."""

from dataclasses import replace

import pytest
import torch

pytestmark = pytest.mark.gpu


def test_paged_cache_equals_static_cache() -> None:
    """A two-pass ragged batch matches static causal attention."""
    from pocketserve.config import ModelConfig
    from pocketserve.model.attention import AttentionPlan
    from pocketserve.model.kv_cache import StaticKVCache
    from pocketserve.model.paged_cache import PagedKVCache

    torch.manual_seed(17)
    config = ModelConfig("test", 128, 1, 4, 2, 32, 128, 128, 1e-6, 10000.0, False)
    device = torch.device("cuda")
    paged = PagedKVCache(config, device, 4)
    static = StaticKVCache(config, device, 2, 48)
    table = torch.tensor([[0, -1, -1], [1, 2, 3]], device=device, dtype=torch.int32)
    for past, lengths, slots in [
        ([0, 0], [1, 20], [0, *range(16, 36)]),
        ([1, 20], [0, 20], list(range(36, 56))),
    ]:
        count = sum(lengths)
        q = torch.randn((count, 4, 32), device=device, dtype=torch.bfloat16)
        k = torch.randn((count, 2, 32), device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        paged_plan = AttentionPlan(
            past_lens=torch.tensor(past, device=device),
            tok_lens=torch.tensor(lengths, device=device),
            cu_seqlens=torch.tensor([0, lengths[0], count], device=device),
            logit_positions=torch.tensor([], device=device, dtype=torch.int64),
            block_tables=table,
            slot_mapping=torch.tensor(slots, device=device),
        )
        static_plan = replace(paged_plan, cache_rows=torch.tensor([0, 1], device=device))
        paged.store(0, k, v, paged_plan)
        static.store(0, k, v, static_plan)
        actual = paged.attention(q, k, v, 0, paged_plan, "triton")
        expected = static.attention(q, k, v, 0, static_plan, "sdpa")
        # The observed BF16 SDPA difference reaches one 0.0078125 output step.
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.008, rtol=0)


@pytest.mark.parametrize("backend", ["triton", "paged_flash"])
def test_decode_attention_captures_in_cuda_graph(backend: str) -> None:
    """Decode metadata keeps graph capture free of host synchronizations."""
    from pocketserve.config import ModelConfig
    from pocketserve.model.attention import AttentionPlan
    from pocketserve.model.paged_cache import PagedKVCache

    config = ModelConfig("test", 128, 1, 4, 2, 32, 128, 128, 1e-6, 10000.0, False)
    device = torch.device("cuda")
    cache = PagedKVCache(config, device, 1)
    q = torch.randn((2, 4, 32), device=device, dtype=torch.bfloat16)
    k = torch.randn((2, 2, 32), device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    plan = AttentionPlan(
        past_lens=torch.tensor([0, 0], device=device),
        tok_lens=torch.tensor([1, 0], device=device),
        cu_seqlens=torch.tensor([0, 1, 1], device=device),
        logit_positions=torch.tensor([0], device=device),
        block_tables=torch.tensor([[0], [-1]], device=device, dtype=torch.int32),
        slot_mapping=torch.tensor([0, -1], device=device),
        is_decode=True,
    )
    cache.store(0, k, v, plan)
    expected = cache.attention(q, k, v, 0, plan, backend)  # type: ignore[arg-type]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = cache.attention(q, k, v, 0, plan, backend)  # type: ignore[arg-type]
    graph.replay()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]), rtol=0, atol=0)


def test_paged_flash_prefill_mixed_rows_and_offsets() -> None:
    """Mixed query lengths and prefixes match Triton across plans and layers."""
    from pocketserve.config import ModelConfig
    from pocketserve.model.attention import AttentionPlan
    from pocketserve.model.paged_cache import PagedKVCache

    torch.manual_seed(29)
    config = ModelConfig("test", 512, 2, 4, 2, 128, 512, 128, 1e-6, 10000.0, False)
    device = torch.device("cuda")
    cache = PagedKVCache(config, device, 5, block_size=256)
    cache.pool.normal_()
    # The engine pads table rows with a valid page ID, not a slot_mapping sentinel.
    tables = torch.tensor([[4, 1], [3, 0], [0, 0]], device=device, dtype=torch.int32)
    plans = [
        AttentionPlan(
            past_lens=torch.tensor([260, 3, 0], device=device),
            tok_lens=torch.tensor([1, 5, 3], device=device),
            cu_seqlens=torch.tensor([0, 1, 6, 9], device=device),
            logit_positions=torch.tensor([], device=device),
            block_tables=tables,
            slot_mapping=torch.tensor([260, 771, 772, 773, 774, 775, 0, 1, 2], device=device),
            is_decode=False,
        ),
        AttentionPlan(
            past_lens=torch.tensor([10, 1, 2], device=device),
            tok_lens=torch.tensor([2, 3, 4], device=device),
            cu_seqlens=torch.tensor([0, 2, 5, 9], device=device),
            logit_positions=torch.tensor([], device=device),
            block_tables=tables,
            slot_mapping=torch.tensor([1034, 1035, 769, 770, 771, 2, 3, 4, 5], device=device),
            is_decode=False,
        ),
    ]
    q = torch.randn((9, 4, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((9, 2, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    for plan in (plans[0], plans[0], plans[1], plans[0]):
        for layer in range(2):
            cache.store(layer, k, v, plan)
            expected = cache.attention(q, k, v, layer, plan, "triton")
            actual = cache.attention(q, k, v, layer, plan, "paged_flash")
            torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.015625)


def test_attention_decides_mode_once_per_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated layers and interleaved plans reuse each pass's mode decision."""
    from pocketserve.config import ModelConfig
    from pocketserve.model.attention import AttentionPlan
    from pocketserve.model.paged_cache import PagedKVCache

    config = ModelConfig("test", 16, 2, 1, 1, 16, 16, 16, 1e-6, 10000.0, False)
    device = torch.device("cuda")
    cache = PagedKVCache(config, device, 1)
    q = torch.ones((1, 1, 16), device=device)
    plan = AttentionPlan(
        past_lens=torch.tensor([0], device=device),
        tok_lens=torch.tensor([1], device=device),
        cu_seqlens=torch.tensor([0, 1], device=device),
        logit_positions=torch.tensor([0], device=device),
        block_tables=torch.tensor([[0]], device=device, dtype=torch.int32),
    )
    other = replace(plan)
    original_all = torch.all
    decisions = 0

    def count_all(value: torch.Tensor) -> torch.Tensor:
        nonlocal decisions
        decisions += 1
        return original_all(value)

    monkeypatch.setattr(torch, "all", count_all)
    for current in (plan, other, plan, other):
        cache.attention(q, q, q, 0, current, "triton")
    assert decisions == 2
