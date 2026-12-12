"""Uncached and static key/value attention implementations."""

from itertools import pairwise
from typing import Protocol

import torch
from torch import Tensor

from nano_infer.config import AttnBackend, ModelConfig
from nano_infer.model.attention import AttentionPlan, causal_attention


class KVCache(Protocol):
    """Interface shared by uncached, static and paged attention."""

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

    def reset(self) -> None:
        """Discard all dynamic entries; static entries are overwritten on reuse."""
        self._dynamic.clear()

    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None:
        """Write each packed sequence into its designated row and positions."""
        if plan.cache_rows is None:
            raise ValueError("StaticKVCache requires cache_rows")
        offsets = plan.cu_seqlens.tolist()
        for index, (row, past) in enumerate(
            zip(plan.cache_rows.tolist(), plan.past_lens.tolist(), strict=True)
        ):
            start, end = offsets[index : index + 2]
            length = end - start
            if past + length > self.max_seq_len:
                raise ValueError("StaticKVCache max_seq_len exceeded")
            if self.concat:
                previous = self._dynamic.get((layer, row))
                if past and previous is None:
                    raise ValueError("StaticKVCache missing previous context")
                if previous is None or past == 0:
                    self._dynamic[layer, row] = (k[start:end], v[start:end])
                else:
                    self._dynamic[layer, row] = (
                        torch.cat((previous[0][:past], k[start:end])),
                        torch.cat((previous[1][:past], v[start:end])),
                    )
            else:
                assert self._storage is not None
                self._storage[layer, 0, row, :, past : past + length] = k[start:end].transpose(0, 1)
                self._storage[layer, 1, row, :, past : past + length] = v[start:end].transpose(0, 1)

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend
    ) -> Tensor:
        """Read each sequence's own cached prefix and apply causal attention."""
        if plan.cache_rows is None:
            raise ValueError("StaticKVCache requires cache_rows")
        offsets = plan.cu_seqlens.tolist()
        outputs: list[Tensor] = []
        for index, (row, past) in enumerate(
            zip(plan.cache_rows.tolist(), plan.past_lens.tolist(), strict=True)
        ):
            start, end = offsets[index : index + 2]
            if self.concat:
                keys, values = self._dynamic[layer, row]
            else:
                assert self._storage is not None
                stop = past + end - start
                keys = self._storage[layer, 0, row, :, :stop].transpose(0, 1)
                values = self._storage[layer, 1, row, :, :stop].transpose(0, 1)
            outputs.append(causal_attention(q[start:end], keys, values, past, backend))
        return torch.cat(outputs, dim=0)
