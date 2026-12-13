"""Uncached and static key/value attention implementations."""

from itertools import pairwise
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from pocketserve.config import AttnBackend, ModelConfig
from pocketserve.model.attention import AttentionPlan, causal_attention


class KVCache(Protocol):
    """Interface shared by uncached, static and paged attention."""

    @property
    def allocated_kv_bytes(self) -> int:
        """Return bytes in allocated KV storage, including quantization scales."""
        ...

    def reset(self) -> None:
        """Clear cache state."""
        ...

    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None:
        """Store the new packed keys and values."""
        ...

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend
    ) -> Tensor:
        """Attend to the packed queries and their sequence histories."""
        ...


class NoKVCache:
    """Recompute causal attention over the entire input on every pass."""

    def __init__(self) -> None:
        """Create a stateless cache."""

    @property
    def allocated_kv_bytes(self) -> int:
        """Return zero because no KV tensors are retained."""
        return 0

    def reset(self) -> None:
        """Reset the stateless cache."""

    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None:
        """The uncached path retains no keys or values."""

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend
    ) -> Tensor:
        """Compute causal attention independently for every packed sequence."""
        offsets = plan.cu_seqlens.tolist()
        outputs = [
            causal_attention(q[start:end], k[start:end], v[start:end], 0, backend)
            for start, end in pairwise(offsets)
        ]
        return torch.cat(outputs, dim=0)


class StaticKVCache:
    """Static row-addressed KV storage, optionally using concatenation instead."""

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device,
        max_batch_size: int,
        max_seq_len: int,
        concat: bool = False,
    ) -> None:
        """Allocate static KV storage or initialize the concatenation variant."""
        self.concat = concat
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self._dynamic: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        self._initialized = torch.zeros(
            (config.num_layers, max_batch_size), dtype=torch.bool, device=device
        )
        self._starts = torch.zeros(
            (config.num_layers, max_batch_size), dtype=torch.int64, device=device
        )
        self._storage = (
            None
            if concat
            else torch.empty(
                (
                    config.num_layers,
                    2,
                    max_batch_size,
                    config.num_kv_heads,
                    max_seq_len,
                    config.head_dim,
                ),
                dtype=torch.bfloat16,
                device=device,
            )
        )

    @property
    def has_live_entries(self) -> bool:
        """Report whether a row has been populated since the last reset."""
        return bool(self._dynamic) if self.concat else bool(self._initialized.any().item())

    @property
    def allocated_kv_bytes(self) -> int:
        """Return bytes in the preallocated buffer or currently retained dynamic KV tensors."""
        if self._storage is not None:
            return self._storage.numel() * self._storage.element_size()
        return sum(t.numel() * t.element_size() for pair in self._dynamic.values() for t in pair)

    def reset(self) -> None:
        """Discard all row contexts without clearing the static data buffer."""
        self._dynamic.clear()
        self._initialized.zero_()

    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None:
        """Write each packed sequence into its designated row and positions."""
        if plan.cache_rows is None:
            raise ValueError("StaticKVCache requires cache_rows")
        if plan.is_decode and not self.concat:
            assert self._storage is not None
            self._starts[layer, plan.cache_rows] = torch.where(
                self._initialized[layer, plan.cache_rows] & (plan.past_lens != 0),
                self._starts[layer, plan.cache_rows],
                plan.past_lens,
            )
            self._storage[layer, 0, plan.cache_rows, :, plan.past_lens] = k
            self._storage[layer, 1, plan.cache_rows, :, plan.past_lens] = v
            self._initialized[layer, plan.cache_rows] = True
            return
        offsets = plan.cu_seqlens.tolist()
        rows, pasts = plan.cache_rows.tolist(), plan.past_lens.tolist()
        for index, (row, past) in enumerate(zip(rows, pasts, strict=True)):
            start, end = offsets[index : index + 2]
            length = end - start
            if past + length > self.max_seq_len:
                raise ValueError("StaticKVCache max_seq_len exceeded")
            if self.concat:
                previous = self._dynamic.get((layer, row))
                if past and previous is None and not plan.is_decode:
                    raise ValueError("StaticKVCache missing previous context")
                if previous is None or past == 0:
                    self._dynamic[layer, row] = (k[start:end].clone(), v[start:end].clone())
                else:
                    self._dynamic[layer, row] = (
                        torch.cat((previous[0][:past], k[start:end])),
                        torch.cat((previous[1][:past], v[start:end])),
                    )
            else:
                assert self._storage is not None
                if past == 0:
                    self._starts[layer, row] = 0
                else:
                    self._starts[layer, row] = torch.where(
                        self._initialized[layer, row], self._starts[layer, row], past
                    )
                self._storage[layer, 0, row, :, past : past + length] = k[start:end].transpose(0, 1)
                self._storage[layer, 1, row, :, past : past + length] = v[start:end].transpose(0, 1)
                if length:
                    self._initialized[layer, row] = True

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend
    ) -> Tensor:
        """Read each sequence's own cached prefix and apply causal attention."""
        if plan.cache_rows is None:
            raise ValueError("StaticKVCache requires cache_rows")
        if plan.is_decode and not self.concat:
            if backend not in ("eager", "sdpa"):
                raise ValueError(f"Unsupported reference attention backend: {backend}")
            assert self._storage is not None
            keys = self._storage[layer, 0, plan.cache_rows]
            values = self._storage[layer, 1, plan.cache_rows]
            queries = q.unsqueeze(2)
            positions = torch.arange(self.max_seq_len, device=q.device)[None, :]
            mask = (positions <= plan.past_lens[:, None]) & (
                positions >= self._starts[layer, plan.cache_rows, None]
            )
            mask = mask[:, None, None, :]
            # Unwritten positions can contain NaNs; masking scores alone cannot hide them.
            invalid = ~mask.transpose(-1, -2)
            keys.masked_fill_(invalid, 0)
            values.masked_fill_(invalid, 0)
            if backend == "sdpa":
                output = F.scaled_dot_product_attention(
                    queries, keys, values, attn_mask=mask, enable_gqa=q.shape[1] != k.shape[1]
                )
            else:
                repeats = q.shape[1] // k.shape[1]
                keys = keys.repeat_interleave(repeats, dim=1)
                values = values.repeat_interleave(repeats, dim=1)
                scores = torch.matmul(queries, keys.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
                scores = scores.masked_fill(~mask, float("-inf"))
                output = torch.matmul(
                    torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype), values
                )
            return output.squeeze(2)
        offsets = plan.cu_seqlens.tolist()
        outputs: list[Tensor] = []
        for index, (row, past) in enumerate(
            zip(plan.cache_rows.tolist(), plan.past_lens.tolist(), strict=True)
        ):
            start, end = offsets[index : index + 2]
            if self.concat:
                keys, values = self._dynamic[layer, row]
                past = keys.shape[0] - (end - start)
            else:
                assert self._storage is not None
                stop = past + end - start
                first = int(self._starts[layer, row].item()) if past else 0
                keys = self._storage[layer, 0, row, :, first:stop].transpose(0, 1)
                values = self._storage[layer, 1, row, :, first:stop].transpose(0, 1)
                past -= first
            outputs.append(causal_attention(q[start:end], keys, values, past, backend))
        return torch.cat(outputs, dim=0)
