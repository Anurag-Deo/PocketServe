"""Tests for paged KV writes."""

import pytest
import torch

pytestmark = pytest.mark.gpu


def test_store_writes_each_token_to_its_slot() -> None:
    """Writes use physical slots independently for each layer and KV kind."""
    from pocketserve.kernels.kv_cache_triton import store_paged, store_paged_reference

    torch.manual_seed(5)
    pool = torch.zeros((2, 2, 5, 16, 2, 32), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((4, 4, 32), device="cuda", dtype=torch.bfloat16)[:, ::2]
    v = torch.randn((4, 4, 32), device="cuda", dtype=torch.bfloat16)[:, ::2]
    slots = torch.tensor([35, 0, 63, 17], device="cuda", dtype=torch.int64)
    reference = torch.zeros_like(pool)
    store_paged_reference(reference, 1, k, v, slots)
    store_paged(pool, 1, k, v, slots)
    torch.testing.assert_close(pool, reference, rtol=0, atol=0)
    torch.testing.assert_close(pool[1, 0].view(-1, 2, 32)[slots], k, rtol=0, atol=0)
    torch.testing.assert_close(pool[1, 1].view(-1, 2, 32)[slots], v, rtol=0, atol=0)
    assert torch.count_nonzero(pool[0]).item() == 0


def test_store_ignores_padding_slots() -> None:
    """A padded slot never corrupts another pool location."""
    from pocketserve.kernels.kv_cache_triton import store_paged

    pool = torch.zeros((2, 2, 1, 16, 2, 32), device="cuda")
    k = torch.ones((2, 2, 32), device="cuda")
    v = torch.full_like(k, 2)
    store_paged(pool, 1, k, v, torch.tensor([0, -1], device="cuda"))
    assert torch.count_nonzero(pool[0]).item() == 0
    torch.testing.assert_close(pool[1, 0, 0, 0], k[0])
    torch.testing.assert_close(pool[1, 1, 0, 0], v[0])
    assert torch.count_nonzero(pool[1, 0, 0, 1:]).item() == 0
    assert torch.count_nonzero(pool[1, 1, 0, 1:]).item() == 0


def test_store_strided_slot_mapping_ignores_padding() -> None:
    """A noncontiguous slot mapping never writes a padding token to slot zero."""
    from pocketserve.kernels.kv_cache_triton import store_paged

    pool = torch.zeros((1, 2, 1, 16, 1, 8), device="cuda")
    keys = torch.ones((2, 1, 8), device="cuda")
    values = keys * 2
    slots = torch.tensor([2, 0, -1, 1], device="cuda")[::2]
    store_paged(pool, 0, keys, values, slots)
    torch.testing.assert_close(pool[0, :, 0, 0], torch.zeros_like(pool[0, :, 0, 0]))
    torch.testing.assert_close(pool[0, 0, 0, 2], keys[0])
    torch.testing.assert_close(pool[0, 1, 0, 2], values[0])


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_eight_bit_store_graph_capture_and_padding(dtype: torch.dtype) -> None:
    """Scaled stores remain graph-capturable and ignore padded slot scales."""
    from pocketserve.kernels.kv_cache_triton import store_paged

    pool = torch.zeros((1, 2, 1, 16, 2, 8), device="cuda", dtype=dtype)
    scales = torch.zeros((1, 2, 1, 16, 2), device="cuda", dtype=torch.float16)
    keys = torch.tensor([[[1.0] * 8, [2.0] * 8], [[100.0] * 8, [200.0] * 8]], device="cuda")
    values = -keys * 2
    slots = torch.tensor([3, 9, -1, 9], device="cuda")[::2]
    store_paged(pool, 0, keys, values, slots, scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_paged(pool, 0, keys, values, slots, scales)
    graph.replay()
    actual = pool[0, :, 0, 3].float() * scales[0, :, 0, 3, :, None].float()
    torch.testing.assert_close(actual, torch.stack((keys[0], values[0])), atol=0.01, rtol=0)
    assert torch.count_nonzero(scales[0, :, 0, :3]).item() == 0
    assert torch.count_nonzero(scales[0, :, 0, 4:]).item() == 0


def test_int8_zero_head_does_not_contaminate_other_heads() -> None:
    """A zero head reconstructs as zero even when another head has a nonzero range."""
    from pocketserve.kernels.kv_cache_triton import store_paged

    pool = torch.zeros((1, 2, 1, 16, 2, 8), device="cuda", dtype=torch.int8)
    scales = torch.zeros((1, 2, 1, 16, 2), device="cuda", dtype=torch.float16)
    keys = torch.zeros((1, 2, 8), device="cuda")
    keys[0, 1] = 17
    values = keys * -2
    store_paged(pool, 0, keys, values, torch.tensor([0], device="cuda"), scales)
    actual = pool[0, :, 0, 0].float() * scales[0, :, 0, 0, :, None].float()
    torch.testing.assert_close(actual, torch.stack((keys[0], values[0])), atol=0.02, rtol=0)
    assert torch.isfinite(actual).all().item()
