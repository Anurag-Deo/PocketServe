"""Reference PyTorch operations used by the Qwen3 model."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Linear(nn.Module):
    """A bias-free linear projection backed by a BF16 weight."""

    def __init__(self, weight: Tensor) -> None:
        """Register a checkpoint matrix without copying it."""
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        """Project the last dimension of x."""
        return F.linear(x, self.weight)


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Apply Qwen RMS normalization with float32 accumulation."""
    fp = x.float()
    normalized = fp * torch.rsqrt(fp.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def qk_norm_rope(
    q: Tensor,
    k: Tensor,
    q_norm_weight: Tensor | None,
    k_norm_weight: Tensor | None,
    positions: Tensor,
    theta: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Normalize query/key heads and apply Qwen's half-split rotary embedding."""
    if q_norm_weight is not None:
        q = rms_norm(q, q_norm_weight, eps)
    if k_norm_weight is not None:
        k = rms_norm(k, k_norm_weight, eps)
    dim = q.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim)
    )
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

    def rotate(x: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    return rotate(q), rotate(k)


def swiglu(gate_up: Tensor) -> Tensor:
    """Apply the SiLU-gated MLP activation to a fused projection."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
