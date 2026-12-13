"""Groupwise INT4 packing and activation-aware calibration."""

from dataclasses import dataclass

import torch
from torch import Tensor

BITS_PER_VALUE = 4
VALUES_PER_WORD = 8


@dataclass(frozen=True)
class PackedInt4:
    """Groupwise INT4 matrix with optional per-input-channel activation factors.

    Nibbles decode as (value - zero_point) * scale. The activation factors
    can be applied either to activations or to decoded matrix columns.
    """

    packed: Tensor
    scales: Tensor
    zero_points: Tensor
    group_size: int
    activation_scale: Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Return the shape of the unpacked weight matrix."""
        return (self.packed.shape[0], self.packed.shape[1] * VALUES_PER_WORD)


def pack_int4(weight: Tensor, group_size: int, search_scale: Tensor | None = None) -> PackedInt4:
    """Quantize each group and pack consecutive input channels into words."""
    if weight.ndim != 2:
        raise ValueError("weight must be a two-dimensional matrix")
    n, k = weight.shape
    if group_size <= 0 or k == 0 or k % group_size:
        raise ValueError("input dimension must be divisible by a positive group size")
    if k % VALUES_PER_WORD:
        raise ValueError("input dimension must be divisible by eight")
    values = weight.float()
    if search_scale is not None:
        if search_scale.shape != (k,) or search_scale.device != weight.device:
            raise ValueError(
                "search_scale must have one value per input channel on the weight device"
            )
        if not torch.all(torch.isfinite(search_scale) & (search_scale > 0)):
            raise ValueError("search_scale values must be finite and positive")
        search_scale = search_scale.float().contiguous()
        values = values / search_scale
    groups = values.reshape(n, k // group_size, group_size)
    low = groups.amin(dim=-1).clamp(max=0)
    high = groups.amax(dim=-1).clamp(min=0)
    raw_scale = (high - low) / 15
    # Zero groups need a nonzero scale, while tiny nonzero groups must survive FP16 storage.
    raw_scale = torch.where(raw_scale == 0, 1.0, raw_scale.clamp(min=2**-24))
    scales = raw_scale.to(torch.float16)
    zero_points = (-low / scales.float()).round().clamp(0, 15).to(torch.float16)
    nibbles = groups / scales.float().unsqueeze(-1) + zero_points.float().unsqueeze(-1)
    nibbles = (
        nibbles.round()
        .clamp(0, 15)
        .to(torch.int64)
        .reshape(n, k // VALUES_PER_WORD, VALUES_PER_WORD)
    )
    shifts = torch.arange(VALUES_PER_WORD, device=weight.device, dtype=torch.int64) * BITS_PER_VALUE
    packed = torch.sum(nibbles << shifts, dim=-1).to(torch.int32)
    return PackedInt4(packed, scales, zero_points, group_size, search_scale)


def unpack_int4(weight: PackedInt4) -> Tensor:
    """Decode the effective BF16 matrix, including any activation factors."""
    n, k = weight.shape
    shifts = (
        torch.arange(VALUES_PER_WORD, device=weight.packed.device, dtype=torch.int32)
        * BITS_PER_VALUE
    )
    nibbles = ((weight.packed.unsqueeze(-1) >> shifts) & 15).reshape(n, k)
    groups = torch.arange(k, device=weight.packed.device) // weight.group_size
    result = (nibbles.float() - weight.zero_points[:, groups].float()) * weight.scales[
        :, groups
    ].float()
    if weight.activation_scale is not None:
        result = result * weight.activation_scale
    return result.to(torch.bfloat16)


def awq_search_scale(weight: Tensor, activations: Tensor, group_size: int = 128) -> Tensor:
    """Choose per-channel scales minimizing calibration output error."""
    if weight.ndim != 2 or activations.ndim != 2 or weight.shape[1] != activations.shape[1]:
        raise ValueError("weight and activations must be matrices with matching input dimensions")
    if activations.device != weight.device or activations.shape[0] == 0:
        raise ValueError("calibration activations must be nonempty and on the weight device")
    k = weight.shape[1]
    if k == 0 or k % VALUES_PER_WORD:
        raise ValueError("input dimension must be a positive multiple of eight")
    x = activations.float()
    original = weight.float()
    importance = x.abs().mean(dim=0).clamp(min=1e-6)
    best_scale = torch.ones(k, device=weight.device, dtype=torch.float32)
    baseline = unpack_int4(pack_int4(weight, group_size)).float()
    best_error = (x @ (baseline - original).T).square().mean().item()
    for step in range(1, 21):
        candidate = importance.pow(-step / 20)
        candidate = candidate / torch.sqrt(candidate.max() * candidate.min())
        reconstructed = unpack_int4(pack_int4(weight, group_size, candidate)).float()
        error = (x @ (reconstructed - original).T).square().mean().item()
        if error < best_error:
            best_error = error
            best_scale = candidate
    return best_scale
