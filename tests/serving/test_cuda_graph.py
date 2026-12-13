"""CUDA graph bucketing preserves live paged attention rows."""

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import KVCache, StaticKVCache
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.serving.cuda_graph import DecodeGraphRunner

pytestmark = pytest.mark.gpu


class AttentionModel:
    """A deterministic model exercising real paged KV storage and attention."""

    def __call__(self, ids: Tensor, positions: Tensor, plan: AttentionPlan, kv: KVCache) -> Tensor:
        x = (ids + positions).to(torch.bfloat16)[:, None, None].expand(-1, 1, 128).contiguous()
        kv.store(0, x, x, plan)
        return kv.attention(x, x, x, 0, plan, "triton").float().reshape(ids.shape[0], -1)


def _cache() -> PagedKVCache:
    config = ModelConfig("test", 128, 1, 1, 1, 128, 128, 32, 1e-6, 10000, True)
    return PagedKVCache(config, torch.device("cuda"), 8, block_size=16)


def test_padded_batch_matches_eager() -> None:
    ids = torch.tensor([1, 2, 3], device="cuda")
    positions = torch.zeros(3, dtype=torch.int64, device="cuda")
    plan = AttentionPlan(
        positions,
        torch.ones_like(positions),
        torch.arange(4, device="cuda"),
        torch.arange(3, device="cuda"),
        block_tables=torch.tensor([[1], [2], [3]], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.tensor([16, 32, 48], device="cuda"),
        is_decode=True,
    )
    model = AttentionModel()
    cache = _cache()
    expected = model(ids, positions, plan, cache)
    runner = DecodeGraphRunner(model, cache, 4, 1, torch.device("cuda"))
    runner.capture_all()
    actual = runner.run(ids, positions, plan)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_static_bucket_miss_never_mutates_live_cache() -> None:
    config = ModelConfig("test", 128, 1, 1, 1, 128, 128, 32, 1e-6, 10000, True)
    cache = StaticKVCache(config, torch.device("cuda"), 2, 8)
    ids = torch.tensor([7], device="cuda")
    positions = torch.zeros(1, dtype=torch.int64, device="cuda")
    plan = AttentionPlan(
        positions,
        torch.ones_like(positions),
        torch.arange(2, device="cuda"),
        positions,
        cache_rows=positions,
        is_decode=True,
    )
    x = torch.full((1, 1, 128), 7, dtype=torch.bfloat16, device="cuda")
    cache.store(0, x, x, plan)
    assert cache._storage is not None
    before = cache._storage.clone()
    runner = DecodeGraphRunner(AttentionModel(), cache, 2, 1, torch.device("cuda"))
    with pytest.raises(RuntimeError, match="captur"):
        runner.run(ids, positions, plan)
    with pytest.raises(RuntimeError, match="captur"):
        runner.capture_all()
    torch.testing.assert_close(cache._storage, before, equal_nan=True)


def test_every_bucket_size_is_captured() -> None:
    runner = DecodeGraphRunner(AttentionModel(), _cache(), 32, 1, torch.device("cuda"))
    runner.capture_all()
    assert set(runner.buckets) == {1, 2, 4, 8, 16, 32}
