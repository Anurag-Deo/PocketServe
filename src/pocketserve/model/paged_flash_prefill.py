"""PyTorch FlashAttention adapter for paged, packed prefill."""

import weakref
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from pocketserve.model.attention import AttentionPlan


@dataclass(frozen=True)
class _Metadata:
    cu_q: Tensor
    cu_k: Tensor
    used: Tensor
    block_table: Tensor
    max_q: int
    max_k: int


class PagedFlashPrefill:
    """Prepare once per plan and reuse its length metadata across model layers."""

    def __init__(self) -> None:
        self._plan: weakref.ReferenceType[AttentionPlan] | None = None
        self._metadata: _Metadata | None = None

    def attention(self, q: Tensor, key: Tensor, value: Tensor, plan: AttentionPlan) -> Tensor:
        """Attend to already-stored pages using bottom-right causal masking."""
        # Import lazily so non-flash backends do not depend on the varlen API.
        from torch.nn.attention.varlen import varlen_attn

        if self._plan is None or self._plan() is not plan:
            if plan.block_tables is None:
                raise ValueError("paged attention requires block_tables")
            used = (plan.past_lens + plan.tok_lens).to(torch.int32)
            cu_k = torch.cat((used.new_zeros(1), used.cumsum(0, dtype=torch.int32)))
            max_q, max_k = torch.stack((plan.tok_lens.max(), used.max())).tolist()
            self._metadata = _Metadata(
                cu_q=plan.cu_seqlens.to(torch.int32),
                cu_k=cu_k,
                used=used,
                block_table=plan.block_tables.to(torch.int32),
                max_q=max_q,
                max_k=max_k,
            )
            self._plan = weakref.ref(plan)
        metadata = self._metadata
        assert metadata is not None
        # Torch 2.15's paged split-KV reduction can misread ragged, small batches.
        # A single explicit split also selects FlashAttention over cuDNN.
        # No auxiliary output is requested, so varlen_attn returns only a Tensor.
        return cast(
            Tensor,
            varlen_attn(
                q,
                key,
                value,
                metadata.cu_q,
                metadata.cu_k,
                metadata.max_q,
                metadata.max_k,
                window_size=(-1, 0),
                enable_gqa=True,
                seqused_k=metadata.used,
                block_table=metadata.block_table,
                num_splits=1,
            ),
        )
