"""GPU tests for packed INT4 matrix multiplication."""

import pytest
import torch

from nano_infer.kernels.w4a16_gemv_triton import int4_matmul
from nano_infer.quant.pack_int4 import awq_search_scale, pack_int4, unpack_int4

pytestmark = pytest.mark.gpu


def _check_matmul(rows: int, n: int, k: int, group_size: int, aware: bool = False) -> None:
    torch.manual_seed(44)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    scale = awq_search_scale(weight, x[: min(rows, 8)]) if aware else None
    packed = pack_int4(weight, group_size, scale)
    expected = (x.float() @ unpack_int4(packed).float().T).to(torch.bfloat16)
    actual = int4_matmul(x, packed)
    assert actual.shape == (rows, n)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=5e-5)


@pytest.mark.parametrize("rows", [1, 3, 17, 512])
def test_matches_unpacked_matmul(rows: int) -> None:
    """Decode and batched results match the independently unpacked matrix."""
    _check_matmul(rows, 256, 2048, 128)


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
    """The kernel reverses channel scaling in decode and batched paths."""
    _check_matmul(rows, 33, 128, 128, aware=True)
