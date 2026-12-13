"""GPU tests for packed INT4 matrix multiplication."""

import pytest
import torch

from pocketserve.kernels.w4a16_gemv_triton import int4_matmul
from pocketserve.quant.pack_int4 import PackedInt4, awq_search_scale, pack_int4, unpack_int4

pytestmark = pytest.mark.gpu


def _raw_weight(packed: PackedInt4) -> torch.Tensor:
    n, k = packed.shape
    shifts = torch.arange(8, device=packed.packed.device) * 4
    nibbles = ((packed.packed.unsqueeze(-1) >> shifts) & 15).reshape(n, k)
    groups = torch.arange(k, device=packed.packed.device) // packed.group_size
    return (nibbles.float() - packed.zero_points[:, groups].float()) * packed.scales[
        :, groups
    ].float()


def _check_matmul(rows: int, n: int, k: int, group_size: int, aware: bool = False) -> None:
    torch.manual_seed(44)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    scale = awq_search_scale(weight, x[: min(rows, 8)]) if aware else None
    packed = pack_int4(weight, group_size, scale)
    if aware:
        assert packed.activation_scale is not None
        expected = ((x.float() * packed.activation_scale) @ _raw_weight(packed).T).to(
            torch.bfloat16
        )
    else:
        expected = (x.float() @ unpack_int4(packed).float().T).to(torch.bfloat16)
    actual = int4_matmul(x, packed)
    assert actual.shape == (rows, n)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=5e-5)


@pytest.mark.parametrize("rows", [1, 3, 17, 512])
def test_matches_unpacked_matmul(rows: int) -> None:
    """Decode and batched results match the independently unpacked matrix."""
    _check_matmul(rows, 256, 2048, 128)


@pytest.mark.parametrize("rows", [513, 2048])
def test_large_prefill_matches_unpacked_matmul(rows: int) -> None:
    """Long prefills, including a partial final tile, have no row limit."""
    _check_matmul(rows, 32, 128, 128)


def test_matches_for_group_size_64() -> None:
    """Different group boundaries use their respective scales."""
    _check_matmul(3, 256, 2048, 64)


def test_non_power_of_two_output_size() -> None:
    """Output tiles correctly mask a partial final tile."""
    _check_matmul(3, 300, 2048, 128)


@pytest.mark.parametrize("rows", [1, 3])
def test_reduction_tail_and_non_aligned_groups(rows: int) -> None:
    """Partial reduction blocks and groups crossing words decode correctly."""
    _check_matmul(rows, 19, 120, 15)


@pytest.mark.parametrize("rows", [1, 17])
def test_calibrated_weights_match_unpacked_matmul(rows: int) -> None:
    """Decode and batched kernels match the FP32 activation-scaled reference."""
    _check_matmul(rows, 33, 128, 128, aware=True)


def test_naive_calibrated_matmul_rounds_dequantized_weight() -> None:
    """Bound BF16 rounding of the dequantized effective weight in the naive path."""
    torch.manual_seed(44)
    x = torch.randn(17, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(33, 128, device="cuda", dtype=torch.bfloat16)
    packed = pack_int4(weight, 128, awq_search_scale(weight, x[:8]))
    assert packed.activation_scale is not None
    reference = (x.float() * packed.activation_scale) @ _raw_weight(packed).T
    naive = x.float() @ unpack_int4(packed).float().T
    max_difference = (naive - reference).abs().max().item()
    assert max_difference < 0.08
