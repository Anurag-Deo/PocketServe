"""Bucketed CUDA graphs with stable decode input and attention buffers."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import KVCache, StaticKVCache
from pocketserve.model.paged_cache import PagedKVCache


@dataclass
class _Captured:
    graph: torch.cuda.CUDAGraph
    ids: Tensor
    positions: Tensor
    plan: AttentionPlan
    output: Tensor


class DecodeGraphRunner:
    """Capture and replay fixed-size model decode graphs, padding unused rows."""

    def __init__(
        self,
        model: Callable[[Tensor, Tensor, AttentionPlan, KVCache], Tensor],
        cache: KVCache,
        max_batch_size: int,
        max_blocks: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_blocks = max_blocks
        self.device = device
        self._graphs: dict[int, _Captured] = {}

    @property
    def buckets(self) -> tuple[int, ...]:
        """Return captured batch sizes."""
        return tuple(sorted(self._graphs))

    def _capture(self, size: int) -> None:
        ids = torch.zeros(size, dtype=torch.int64, device=self.device)
        positions = torch.zeros_like(ids)
        past = torch.zeros_like(ids)
        lens = torch.ones_like(ids)
        rows = torch.arange(size, device=self.device, dtype=torch.int64)
        paged = isinstance(self.cache, PagedKVCache)
        plan = AttentionPlan(
            past,
            lens,
            torch.arange(size + 1, device=self.device),
            rows,
            cache_rows=None if paged else rows.clone(),
            block_tables=torch.zeros((size, self.max_blocks), dtype=torch.int32, device=self.device)
            if paged
            else None,
            slot_mapping=torch.full_like(ids, -1) if paged else None,
            is_decode=True,
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            self.model(ids, positions, plan, self.cache)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            output = self.model(ids, positions, plan, self.cache)
        self._graphs[size] = _Captured(graph, ids, positions, plan, output)

    def capture_all(self) -> None:
        """Capture every power-of-two bucket before static cache rows become live."""
        if isinstance(self.cache, StaticKVCache) and self.cache.has_live_entries:
            raise RuntimeError("static decode graphs must be captured before cache rows are live")
        size = 1
        while size <= self.max_batch_size:
            if size not in self._graphs:
                self._capture(size)
            size *= 2
        if self.max_batch_size not in self._graphs:
            self._capture(self.max_batch_size)

    def run(
        self,
        ids: Tensor,
        positions: Tensor,
        plan: AttentionPlan,
        padding_rows: list[int] | None = None,
    ) -> Tensor:
        """Replay a decode plan and return the live rows' logits."""
        count = ids.numel()
        if count == 0 or count > self.max_batch_size:
            raise ValueError("decode batch is outside graph capacity")
        size = min(2 ** (count - 1).bit_length(), self.max_batch_size)
        if size not in self._graphs:
            raise RuntimeError("decode graph bucket must be captured before requests are admitted")
        item = self._graphs[size]
        item.ids.zero_()
        item.ids[:count].copy_(ids)
        item.positions.zero_()
        item.positions[:count].copy_(positions)
        item.plan.past_lens.zero_()
        item.plan.past_lens[:count].copy_(plan.past_lens)
        item.plan.tok_lens.zero_()
        item.plan.tok_lens[:count].copy_(plan.tok_lens)
        if item.plan.block_tables is not None:
            if (
                plan.block_tables is None
                or plan.slot_mapping is None
                or item.plan.slot_mapping is None
            ):
                raise ValueError("paged decode requires block tables and slot mapping")
            item.plan.block_tables.zero_()
            item.plan.block_tables[:count, : plan.block_tables.shape[1]].copy_(plan.block_tables)
            item.plan.slot_mapping.fill_(-1)
            item.plan.slot_mapping[:count].copy_(plan.slot_mapping)
        elif item.plan.cache_rows is not None:
            if plan.cache_rows is None:
                raise ValueError("static decode requires cache rows")
            item.plan.cache_rows[:count].copy_(plan.cache_rows)
            if size > count:
                if padding_rows is None or len(padding_rows) < size - count:
                    raise ValueError("static graph padding requires unused cache rows")
                item.plan.cache_rows[count:].copy_(
                    torch.tensor(
                        padding_rows[: size - count], dtype=torch.int64, device=self.device
                    )
                )
        item.graph.replay()
        return item.output[:count]
