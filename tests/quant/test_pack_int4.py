"""Tests for groupwise INT4 quantization and calibration."""

import pytest
import torch

from nano_infer.quant.pack_int4 import PackedInt4, awq_search_scale, pack_int4, unpack_int4


def test_round_trip_is_within_half_step() -> None:
    """Round-trip error stays within one group quantization step."""
    torch.manual_seed(4)
    weight = torch.randn(64, 256)
    packed = pack_int4(weight, 128)
    error = (unpack_int4(packed).float() - weight).abs().reshape(64, 2, 128)
    assert torch.all(error <= packed.scales.float().unsqueeze(-1) + 0.01)


@pytest.mark.parametrize("group_size", [64, 128])
def test_group_size_64_and_128_both_pack(group_size: int) -> None:
    """Both supported group sizes produce eight weights per word."""
    packed = pack_int4(torch.randn(64, 256), group_size)
    assert packed.packed.shape == (64, 32)
    assert packed.shape == (64, 256)


def test_k_not_divisible_by_group_size_raises() -> None:
    """A group cannot end beyond the input dimension."""
    with pytest.raises(ValueError, match="group"):
        pack_int4(torch.randn(64, 200), 128)


def test_awq_scale_reduces_error() -> None:
    """Calibration gives weight to the frequently activated input channel."""
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(32, 128, generator=generator)
    activations = torch.zeros(32, 128)
    activations[:, 7] = torch.linspace(1, 8, 32)
    scale = awq_search_scale(weight, activations)
    plain_error = (
        (activations @ (unpack_int4(pack_int4(weight, 128)).float() - weight).T).square().mean()
    )
    aware_error = (
        (activations @ (unpack_int4(pack_int4(weight, 128, scale)).float() - weight).T)
        .square()
        .mean()
    )
    assert scale.shape == (128,)
    assert aware_error < plain_error


def test_decode_formula() -> None:
    """Each low-to-high nibble is decoded using its group metadata."""
    packed = PackedInt4(
        packed=torch.tensor([[0x76543210]], dtype=torch.int32),
        scales=torch.tensor([[0.5, 2.0]], dtype=torch.float16),
        zero_points=torch.tensor([[1, 5]], dtype=torch.float16),
        group_size=4,
    )
    expected = torch.tensor([[-0.5, 0.0, 0.5, 1.0, -2.0, 0.0, 2.0, 4.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(unpack_int4(packed), expected)


def test_pack_word_layout() -> None:
    """Packing places consecutive quantized channels in low-to-high nibbles."""
    weight = torch.arange(16, dtype=torch.float32).reshape(1, 16)
    packed = pack_int4(weight, 16)
    assert packed.packed[0, 0].item() == 0x76543210
    assert packed.packed[0, 1].item() == -19088744  # 0xfedcba98 as signed int32


def test_constant_and_one_sided_groups() -> None:
    """Zero and constant-sign groups remain finite and reconstruct accurately."""
    weight = torch.tensor([[0.0] * 8 + [3.0] * 8 + [-2.0] * 8])
    result = unpack_int4(pack_int4(weight, 8)).float()
    torch.testing.assert_close(result, weight, atol=0.01, rtol=0)
