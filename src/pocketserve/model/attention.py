"""Metadata and reference attention for packed sequences."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pocketserve.config import AttnBackend


@dataclass(frozen=True)
class AttentionPlan:
    """Describe packed tokens, sequence lengths and cache locations for one pass."""

    past_lens: Tensor
    tok_lens: Tensor
    cu_seqlens: Tensor
    logit_positions: Tensor
    cache_rows: Tensor | None = None
    block_tables: Tensor | None = None
    slot_mapping: Tensor | None = None
    # An explicit flag wins; otherwise infer once outside capture, or use prefill while capturing.
    is_decode: bool | None = None

    @property
    def num_tokens(self) -> int:
        """Return the packed token count."""
        return int(self.cu_seqlens[-1].item())


def causal_attention(q: Tensor, k: Tensor, v: Tensor, past: int, backend: AttnBackend) -> Tensor:
    """Attend to a sequence including its cached prefix, preserving grouped heads."""
    if backend not in ("eager", "sdpa"):
        raise ValueError(f"Unsupported reference attention backend: {backend}")
    if q.shape[0] == 0:
        return q
    qh = q.transpose(0, 1).unsqueeze(0)
    kh = k.transpose(0, 1).unsqueeze(0)
    vh = v.transpose(0, 1).unsqueeze(0)
    q_len, k_len = q.shape[0], k.shape[0]
    mask = None
    causal = past == 0 and q_len > 1
    if past > 0 and q_len > 1:
        mask = (
            torch.arange(k_len, device=q.device)[None, :]
            <= past + torch.arange(q_len, device=q.device)[:, None]
        )
    if backend == "sdpa":
        output = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=mask, is_causal=causal, enable_gqa=q.shape[1] != k.shape[1]
        )
    else:
        repeats = q.shape[1] // k.shape[1]
        kh = kh.repeat_interleave(repeats, dim=1)
        vh = vh.repeat_interleave(repeats, dim=1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        if causal:
            mask = torch.ones((q_len, k_len), device=q.device, dtype=torch.bool).tril()
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        output = torch.matmul(torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype), vh)
    return output.squeeze(0).transpose(0, 1)
