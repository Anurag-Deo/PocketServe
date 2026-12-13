"""Correctness tests for paged decode and causal prefill attention."""

import math

import pytest
import torch
from torch import Tensor

pytestmark = pytest.mark.gpu


def _reference(q: Tensor, k: Tensor, v: Tensor, table: Tensor, length: int) -> Tensor:
    if length == 0:
        return torch.zeros_like(q)
    indices = table[: (length + k.shape[1] - 1) // k.shape[1]].long()
    keys = k[indices].flatten(0, 1)[:length].float()
    values = v[indices].flatten(0, 1)[:length].float()
    groups = q.shape[0] // keys.shape[1]
    keys = keys.repeat_interleave(groups, dim=1)
    values = values.repeat_interleave(groups, dim=1)
    scores = torch.einsum("hd,lhd->hl", q.float(), keys) / math.sqrt(q.shape[-1])
    return torch.einsum("hl,lhd->hd", scores.softmax(dim=-1), values).to(q.dtype)


def test_decode_matches_reference() -> None:
    """Decode handles mixed lengths, shared blocks, GQA, and multiple splits."""
    from pocketserve.kernels.paged_attn_triton import (
        paged_decode_attention,
        paged_decode_attention_reference,
    )

    torch.manual_seed(8)
    k = torch.randn((30, 16, 2, 32), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn((5, 8, 32), device="cuda", dtype=torch.bfloat16)[:, ::2]
    tables = torch.zeros((5, 19), device="cuda", dtype=torch.int32)
    tables[0, 0] = 1
    tables[1, 0] = 1
    tables[2, :2] = torch.tensor([2, 3], device="cuda")
    tables[3, :4] = torch.tensor([4, 5, 6, 7], device="cuda")
    tables[4, :] = torch.arange(8, 27, device="cuda", dtype=torch.int32)
    lengths = [1, 16, 17, 64, 300]
    seq_lens = torch.tensor(lengths, device="cuda")
    actual = paged_decode_attention(q, k, v, tables, seq_lens)
    expected = torch.stack([_reference(q[i], k, v, tables[i], n) for i, n in enumerate(lengths)])
    reference = paged_decode_attention_reference(q, k, v, tables, seq_lens)
    torch.testing.assert_close(reference, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.004)


def test_attention_strided_lengths() -> None:
    """All length and offset vectors may be noncontiguous views."""
    from pocketserve.kernels.paged_attn_triton import paged_decode_attention
    from pocketserve.kernels.paged_prefill_attn_triton import paged_prefill_attention

    torch.manual_seed(93)
    keys = torch.randn((3, 16, 1, 16), device="cuda")
    values = torch.randn_like(keys)
    table = torch.tensor([[0], [1], [2]], dtype=torch.int32, device="cuda")
    q = torch.randn((3, 2, 16), device="cuda")
    lengths = torch.tensor([3, 0, 4, 0, 5, 0], device="cuda")[::2]
    torch.testing.assert_close(
        paged_decode_attention(q, keys, values, table, lengths),
        paged_decode_attention(q, keys, values, table, lengths.contiguous()),
    )
    past = torch.tensor([1, 0, 0, 0, 4, 0], device="cuda")[::2]
    cu = torch.tensor([0, 0, 2, 0, 2, 0, 3, 0], device="cuda")[::2]
    torch.testing.assert_close(
        paged_prefill_attention(q, keys, values, table, past, cu),
        paged_prefill_attention(q, keys, values, table, past.contiguous(), cu.contiguous()),
    )


def test_attention_strided_block_tables() -> None:
    """Decode and ragged prefill honor both strides of a block-table view."""
    from pocketserve.kernels.paged_attn_triton import paged_decode_attention
    from pocketserve.kernels.paged_prefill_attn_triton import paged_prefill_attention

    torch.manual_seed(91)
    keys = torch.randn((4, 16, 1, 16), device="cuda")
    values = torch.randn_like(keys)
    table = torch.tensor([[0, 3], [1, 2], [2, 0]], device="cuda", dtype=torch.int32)[:, ::2]
    q = torch.randn((3, 2, 16), device="cuda")
    lengths = torch.tensor([3, 4, 5], device="cuda")
    actual = paged_decode_attention(q, keys, values, table, lengths)
    expected = paged_decode_attention(q, keys, values, table.contiguous(), lengths)
    torch.testing.assert_close(actual, expected)
    cu = torch.tensor([0, 2, 2, 3], device="cuda")
    past = torch.tensor([1, 0, 4], device="cuda")
    actual = paged_prefill_attention(q, keys, values, table, past, cu)
    expected = paged_prefill_attention(q, keys, values, table.contiguous(), past, cu)
    torch.testing.assert_close(actual, expected)


def test_attention_strided_block_columns() -> None:
    """Both kernels use the column stride for positions in later blocks."""
    from pocketserve.kernels.paged_attn_triton import paged_decode_attention
    from pocketserve.kernels.paged_prefill_attn_triton import paged_prefill_attention

    torch.manual_seed(92)
    keys = torch.randn((6, 16, 1, 16), device="cuda")
    values = torch.randn_like(keys)
    tables = torch.tensor([[0, 4, 1, 5], [2, 5, 3, 4]], device="cuda", dtype=torch.int32)
    table = tables[:, ::2]
    q = torch.randn((2, 2, 16), device="cuda")
    lengths = torch.tensor([17, 17], device="cuda")
    torch.testing.assert_close(
        paged_decode_attention(q, keys, values, table, lengths),
        paged_decode_attention(q, keys, values, table.contiguous(), lengths),
    )
    past = torch.tensor([16, 16], device="cuda")
    cu = torch.tensor([0, 1, 2], device="cuda")
    torch.testing.assert_close(
        paged_prefill_attention(q, keys, values, table, past, cu),
        paged_prefill_attention(q, keys, values, table.contiguous(), past, cu),
    )


def test_prefill_launches_one_program_per_query_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ragged batches do not launch idle sequence-by-query programs."""
    import pocketserve.kernels.paged_prefill_attn_triton as prefill

    original = prefill._prefill_kernel
    grids: list[tuple[int, ...]] = []

    class RecordingKernel:
        """Record the launch grid while executing the original kernel."""

        def __getitem__(self, grid: tuple[int, ...]) -> object:
            grids.append(grid)
            return original[grid]

    monkeypatch.setattr(prefill, "_prefill_kernel", RecordingKernel())
    q = torch.randn((3, 2, 16), device="cuda")
    keys = torch.randn((2, 16, 1, 16), device="cuda")
    values = torch.randn_like(keys)
    table = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    past = torch.tensor([0, 0], device="cuda")
    cu = torch.tensor([0, 2, 3], device="cuda")
    actual = prefill.paged_prefill_attention(q, keys, values, table, past, cu)
    expected = prefill.paged_prefill_attention_reference(q, keys, values, table, past, cu)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert grids == [(3, 2)]


def test_decode_with_zero_length_sequence_returns_zeros() -> None:
    """A padded table entry is never dereferenced for an empty sequence."""
    from pocketserve.kernels.paged_attn_triton import paged_decode_attention

    q = torch.randn((2, 4, 32), device="cuda")
    k = torch.randn((1, 16, 2, 32), device="cuda")
    v = torch.randn_like(k)
    table = torch.tensor([[0], [-1]], device="cuda", dtype=torch.int32)
    actual = paged_decode_attention(q, k, v, table, torch.tensor([1, 0], device="cuda"))
    torch.testing.assert_close(actual[0], _reference(q[0], k, v, table[0], 1))
    torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]), rtol=0, atol=0)


def test_prefill_chunk_matches_full_attention() -> None:
    """An earlier chunk and the current chunk match full causal attention."""
    from pocketserve.kernels.kv_cache_triton import store_paged
    from pocketserve.kernels.paged_prefill_attn_triton import (
        paged_prefill_attention,
        paged_prefill_attention_reference,
    )

    torch.manual_seed(12)
    q = torch.randn((70, 8, 32), device="cuda", dtype=torch.float32)[:, ::2]
    keys = torch.randn((70, 2, 32), device="cuda")
    values = torch.randn_like(keys)
    pool = torch.empty((1, 2, 5, 16, 2, 32), device="cuda")
    table = torch.tensor([[3, 1, 4, 0, 2]], device="cuda", dtype=torch.int32)
    positions = torch.arange(70, device="cuda")
    slots = table[0, positions // 16].long() * 16 + positions % 16
    store_paged(pool, 0, keys[:40], values[:40], slots[:40])
    store_paged(pool, 0, keys[40:], values[40:], slots[40:])
    k, v = pool[0, 0], pool[0, 1]
    past = torch.tensor([40], device="cuda")
    cu = torch.tensor([0, 30], device="cuda")
    actual = paged_prefill_attention(q[40:], k, v, table, past, cu)
    full = paged_prefill_attention(
        q, k, v, table, torch.tensor([0], device="cuda"), torch.tensor([0, 70], device="cuda")
    )
    expected = torch.stack([_reference(q[i], k, v, table[0], i + 1) for i in range(40, 70)])
    reference = paged_prefill_attention_reference(q[40:], k, v, table, past, cu)
    torch.testing.assert_close(reference, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual, full[40:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_prefill_chunk_is_causal_inside_the_chunk() -> None:
    """Queries cannot observe later tokens, including at block boundaries."""
    from pocketserve.kernels.paged_prefill_attn_triton import paged_prefill_attention

    torch.manual_seed(13)
    q = torch.randn((19, 4, 32), device="cuda")
    k = torch.randn((2, 16, 2, 32), device="cuda")
    v = torch.randn_like(k)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    actual = paged_prefill_attention(
        q, k, v, table, torch.tensor([0], device="cuda"), torch.tensor([0, 19], device="cuda")
    )
    expected = torch.stack([_reference(q[i], k, v, table[0], i + 1) for i in range(19)])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
