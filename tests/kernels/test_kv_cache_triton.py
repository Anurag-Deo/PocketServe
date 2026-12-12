"""Tests for paged KV writes."""

import pytest
import torch

pytestmark = pytest.mark.gpu


def test_store_writes_each_token_to_its_slot() -> None:
    """Writes use physical slots independently for each layer and KV kind."""
    from nano_infer.kernels.kv_cache_triton import store_paged, store_paged_reference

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
    from nano_infer.kernels.kv_cache_triton import store_paged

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
    from nano_infer.kernels.kv_cache_triton import store_paged

    pool = torch.zeros((1, 2, 1, 16, 1, 8), device="cuda")
    keys = torch.ones((2, 1, 8), device="cuda")
    values = keys * 2
    slots = torch.tensor([2, 0, -1, 1], device="cuda")[::2]
    store_paged(pool, 0, keys, values, slots)
    torch.testing.assert_close(pool[0, :, 0, 0], torch.zeros_like(pool[0, :, 0, 0]))
    torch.testing.assert_close(pool[0, 0, 0, 2], keys[0])
    torch.testing.assert_close(pool[0, 1, 0, 2], values[0])
