"""Reference PyTorch operations used by the Qwen3 model."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pocketserve.config import QuantMode
from pocketserve.kernels.w4a16_gemv_triton import int4_matmul
from pocketserve.quant.fp8_linear import FP8Linear
from pocketserve.quant.pack_int4 import PackedInt4, pack_int4, unpack_int4


class Linear(nn.Module):
    """Bias-free BF16, groupwise INT4 or row-scaled FP8 projection."""

    def __init__(self, weight: Tensor) -> None:
        """Register a checkpoint matrix without copying it."""
        super().__init__()
        self.weight: Tensor | PackedInt4 | FP8Linear = nn.Parameter(weight, requires_grad=False)
        self.quant: QuantMode = "bf16"

    def quantize(self, mode: QuantMode, group_size: int, scale: Tensor | None = None) -> None:
        """Replace the BF16 matrix with the selected quantized representation."""
        if mode not in ("int4_naive", "int4_triton", "fp8") or not isinstance(self.weight, Tensor):
            raise ValueError("quantize requires a BF16 linear and an INT4 or FP8 mode")
        packed = (
            FP8Linear(self.weight) if mode == "fp8" else pack_int4(self.weight, group_size, scale)
        )
        del self.weight
        self.weight = packed
        self.quant = mode

    def forward(self, x: Tensor) -> Tensor:
        """Project the last dimension of x."""
        if isinstance(self.weight, Tensor):
            return F.linear(x, self.weight)
        if isinstance(self.weight, FP8Linear):
            return self.weight(x)
        if self.quant == "int4_naive":
            return F.linear(x, unpack_int4(self.weight))
        if self.quant == "int4_triton":
            shape = x.shape[:-1]
            return int4_matmul(x.reshape(-1, x.shape[-1]), self.weight).reshape(*shape, -1)
        raise ValueError(f"Unsupported model quantization: {self.quant}")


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
