"""Paged KV cache backed by Triton storage and attention kernels."""

import weakref

import torch
from torch import Tensor

from pocketserve.config import AttnBackend, ModelConfig
from pocketserve.kernels.kv_cache_triton import store_paged
from pocketserve.kernels.paged_attn_triton import paged_decode_attention
from pocketserve.kernels.paged_prefill_attn_triton import paged_prefill_attention
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.paged_flash_prefill import PagedFlashPrefill


class PagedKVCache:
    """Store all layers' K and V in a shared pool of fixed-size blocks."""

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device,
        num_blocks: int,
        dtype: torch.dtype = torch.bfloat16,
        block_size: int = 16,
    ) -> None:
        """Allocate the physical block pool for all model layers."""
        if dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float8_e4m3fn,
            torch.int8,
        ):
            raise ValueError(f"unsupported paged KV dtype: {dtype}")
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self._decode_modes: dict[int, tuple[weakref.ReferenceType[AttentionPlan], bool]] = {}
        self._flash_prefill: PagedFlashPrefill | None = None
        self.pool = torch.zeros(
            (config.num_layers, 2, num_blocks, block_size, config.num_kv_heads, config.head_dim),
            device=device,
            dtype=dtype,
        )
        self.scales: Tensor | None = (
            torch.zeros(
                (config.num_layers, 2, num_blocks, block_size, config.num_kv_heads),
                device=device,
                dtype=torch.float16,
            )
            if dtype in (torch.int8, torch.float8_e4m3fn)
            else None
        )

    @property
    def num_blocks(self) -> int:
        """Return the number of physical blocks in the pool."""
        return self.pool.shape[2]

    @property
    def allocated_kv_bytes(self) -> int:
        """Return the physical bytes allocated for KV values and their scales."""
        pool_bytes = self.pool.numel() * self.pool.element_size()
        scale_bytes = 0 if self.scales is None else self.scales.numel() * self.scales.element_size()
        return pool_bytes + scale_bytes

    def reset(self) -> None:
        """Clear the cached keys and values."""
        self.pool.zero_()
        if self.scales is not None:
            self.scales.zero_()

    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None:
        """Write this pass's keys and values to its assigned slots."""
        if plan.slot_mapping is None:
            raise ValueError("paged attention requires slot_mapping")
        store_paged(self.pool, layer, k, v, plan.slot_mapping, self.scales)

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend
    ) -> Tensor:
        """Read stored KV through the block table with the selected paged backend."""
        if backend not in ("triton", "paged_flash"):
            raise ValueError("paged KV cache requires a paged attention backend")
        if plan.block_tables is None:
            raise ValueError("paged attention requires block_tables")
        key_cache, value_cache = self.pool[layer, 0], self.pool[layer, 1]
        key_scales = self.scales[layer, 0] if self.scales is not None else None
        value_scales = self.scales[layer, 1] if self.scales is not None else None
        is_decode = plan.is_decode
        if is_decode is None:
            key = id(plan)
            cached = self._decode_modes.get(key)
            if cached is None:
                is_decode = bool(torch.all(plan.tok_lens == 1))
                self._decode_modes[key] = (
                    weakref.ref(plan, lambda _: self._decode_modes.pop(key, None)),
                    is_decode,
                )
            else:
                is_decode = cached[1]
        if is_decode:
            return paged_decode_attention(
                q,
                key_cache,
                value_cache,
                plan.block_tables,
                plan.past_lens + plan.tok_lens,
                key_scales,
                value_scales,
            )
        if backend == "paged_flash":
            if self._flash_prefill is None:
                self._flash_prefill = PagedFlashPrefill()
            return self._flash_prefill.attention(q, key_cache, value_cache, plan)
        return paged_prefill_attention(
            q,
            key_cache,
            value_cache,
            plan.block_tables,
            plan.past_lens,
            plan.cu_seqlens,
            key_scales,
            value_scales,
        )
